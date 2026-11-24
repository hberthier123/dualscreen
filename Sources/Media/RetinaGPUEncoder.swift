#if os(macOS)
    import Compression
    import CoreVideo
    import Foundation
    import IOSurface
    import Metal

    /// Single-Command-Buffer, 100%-Indirect-Dispatched Metal GPU encoder for the 5K path on Apple Silicon.
    ///
    /// Executes the entire 5K encode pipeline in ONE synchronous Metal command buffer with GPU-driven
    /// `dispatchThreadgroups(indirectBuffer:)` so every downstream pass (Smart Text classify, ref copy,
    /// motion pack, Tag 8 rank/encode, Tag 9 YCoCg prep/encode, compaction, wire packing) launches ONLY
    /// the exact strips/blocks that need work (zero idle threadgroups on typing, scrolling, or windowed video!).
    final class RetinaGPUEncoder {
        private typealias F = RetinaFrame

        // Shared GPU structs (layouts match Metal shader verbatim).
        struct StripInfo {
            var rawChanged: UInt32
            var changed: UInt32
            var changedTilesLo: UInt32
            var changedTilesHi: UInt32
            var flatCount: UInt32
            var crispYCount: UInt32
            var sharpFlatChroma: UInt32
            var hasNarrowStrokes: UInt32
            var dirtyFlatCount: UInt32
            var dirtyCrispYCount: UInt32
            var dirtySharpFlatChroma: UInt32
            var dirtyHasNarrowStrokes: UInt32
            var fpLo: UInt32
            var fpHi: UInt32
        }
        struct CacheMeta {
            var valid: UInt32
            var fpLo: UInt32
            var fpHi: UInt32
            var pad: UInt32
        }
        struct MotionVote {
            var dx: Int32
            var dy: Int32
        }
        struct MotionHint {
            var hintX: Int32
            var hintY: Int32
            var movedX: Int32
            var movedY: Int32
        }
        struct MotionPlanGPU {
            var dx: Int32
            var dy: Int32
            var movedLo: UInt32
            var movedHi: UInt32
            var dirtyLo: UInt32
            var dirtyHi: UInt32
            var dirtyCount: UInt32
            // 0=skip/reuse, 1=motion, 2=photo8, 3=photo10, 4=photoRank, 5=chroma422, 6=chroma420,
            // 7=cpuFallback, 8=chroma422Tiles, 9=chroma420Tiles
            var route: UInt32
            var residualOffset: UInt32
            var pad0: UInt32
            var pad1: UInt32
            var pad2: UInt32
        }
        struct WirePackPlan {
            var packed: UInt32
            var totalBytes: UInt32
            var changedCount: UInt32
            var pad: UInt32
            var stripOffset: (
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32
            )
            var stripSize: (
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32
            )
            var packedStrips: (
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
                UInt32, UInt32, UInt32, UInt32, UInt32
            )
        }
        struct FrameParams {
            var hasPrev: UInt32 = 0
            var depth8: UInt32 = 0
            var motionCopies: UInt32 = 0
            var photoEnabled: UInt32 = 0
            var photoRank: UInt32 = 0
            var chromaEnabled: UInt32 = 0
            var predict420: UInt32 = 0
            var mergeChroma: UInt32 = 0
            var chromaTiles: UInt32 = 0
            var qualityMode: UInt32 = 0  // 0=lossless444, 1=smart422, 2=smart420, 3=chroma422, 4=chroma420
            var writeRawPrev: UInt32 = 0
            var cacheCount: UInt32 = 0
            var lastMaskLo: UInt32 = 0
            var lastMaskHi: UInt32 = 0
            var forceLo: UInt32 = 0
            var forceHi: UInt32 = 0
            var prevChromaLo: UInt32 = 0
            var prevChromaHi: UInt32 = 0
            var eligibleStashLo: UInt32 = 0
            var eligibleStashHi: UInt32 = 0
            var frameNumLo: UInt32 = 0
            var frameNumHi: UInt32 = 0
            var wireSlabCap: UInt32 = 0
            var guessCount: UInt32 = 0
            var guess0X: Int32 = 0
            var guess0Y: Int32 = 0
            var guess1X: Int32 = 0
            var guess1Y: Int32 = 0
            var guess2X: Int32 = 0
            var guess2Y: Int32 = 0
            var pad0: UInt32 = 0
            var pad1: UInt32 = 0
        }

        // Indirect dispatch argument buffer byte offsets (each slot = 16 bytes: {x, y, z, pad}).
        private static let indMotionPack   = 0 * 16
        private static let indRefCopy      = 1 * 16
        private static let indRankHist     = 2 * 16
        private static let indPhotoEncode  = 3 * 16
        private static let indYcocgPrep    = 4 * 16
        private static let indChromaBlocks = 5 * 16
        private static let indCompact      = 6 * 16
        private static let indPackWire     = 7 * 16
        private static let indClassify     = 8 * 16

        static let maxBlocksPerStrip = 160
        static let blockStride = 8208  // >= 8 + 32 * 256 (8200), 16-byte aligned
        static let maxMotionDirtyTiles = 20
        static let motionTileWords = 128 * 64  // 8192 words = 32 KB
        static let maxCacheSlots = 128

        let device: MTLDevice
        private let queue: MTLCommandQueue
        private let diffTilesPSO: MTLComputePipelineState
        private let diffTilesVec4PSO: MTLComputePipelineState?
        private let fingerprintPSO: MTLComputePipelineState
        private let cacheMatchPSO: MTLComputePipelineState
        private let motionSearchPSO: MTLComputePipelineState
        private let motionHintPSO: MTLComputePipelineState
        private let motionEvalPSO: MTLComputePipelineState
        private let classifyPlanPSO: MTLComputePipelineState
        private let classifyPSO: MTLComputePipelineState
        private let routeStripsPSO: MTLComputePipelineState
        private let motionPackPSO: MTLComputePipelineState
        private let refCopyPSO: MTLComputePipelineState
        private let rankHistPSO: MTLComputePipelineState
        private let photoEncodePSO: MTLComputePipelineState
        private let ycocg422PrepPSO: MTLComputePipelineState
        private let chroma422PSO: MTLComputePipelineState
        private let ycocg420PrepPSO: MTLComputePipelineState
        private let chroma420PSO: MTLComputePipelineState
        private let compactPSO: MTLComputePipelineState
        private let packWirePlanPSO: MTLComputePipelineState
        private let packWireAutoPSO: MTLComputePipelineState

        private let stripInfoBuf: MTLBuffer
        private let cacheMetaBuf: MTLBuffer
        private let reuseSlotsBuf: MTLBuffer
        private let skipMotionBuf: MTLBuffer
        private let votesBuf: MTLBuffer
        private let hintBuf: MTLBuffer
        private let plansBuf: MTLBuffer
        private let indirectArgsBuf: MTLBuffer
        private let dispatchListsBuf: MTLBuffer
        private let dirtyResBuf: MTLBuffer
        private let rankHistBuf: MTLBuffer
        private let rankMapBuf: MTLBuffer
        private let rankOkBuf: MTLBuffer
        private let ycocgBuf: MTLBuffer
        private let blockOutBuf: MTLBuffer
        private let blockSizesBuf: MTLBuffer
        private let compactOutBuf: MTLBuffer
        private let compactSizesBuf: MTLBuffer
        private let wirePlanBuf: MTLBuffer
        private let dummyBuf: MTLBuffer

        private var refBuffers = [UnsafeMutableRawPointer: MTLBuffer]()
        private var cacheBufferPtr: UnsafeMutableRawPointer?
        private var cacheStorageBuf: MTLBuffer?
        private var syncedCacheVersion: UInt64 = .max
        private struct BoundTex { let texture: MTLTexture; let texture4: MTLTexture?; var lastRun: Int }
        private var textures = [IOSurfaceID: BoundTex]()
        private var runs = 0
        private(set) var lastWasCold = true

        private static let metalSource = """
            #include <metal_stdlib>
            using namespace metal;

            constant uint W = 5120u;
            constant uint H = 2880u;
            constant uint ROWS = 64u;
            constant uint STRIPS = 45u;
            constant uint TILES = 40u;
            constant uint STRIP_WORDS = W * ROWS;          // 327680
            constant uint STRIP_UINT4S = STRIP_WORDS / 4u; // 81920
            constant uint STRIP_BYTES = STRIP_WORDS * 4u;  // 1310720
            constant uint BLOCK_WORDS = 2048u;
            constant uint BLOCK_STRIDE = 8208u;
            constant uint MAX_BLOCKS = 160u;
            constant uint PIECE_WORDS = 10240u;            // 5 * 2048
            constant uint PIECE_BYTES = 40960u;
            constant uint MOTION_TILE_WORDS = 128u * 64u;  // 8192
            constant uint LUMA420_TOTAL = STRIPS * ROWS * 1280u; // 3686400

            struct StripInfo {
                atomic_uint rawChanged;
                atomic_uint changed;
                atomic_uint changedTilesLo;
                atomic_uint changedTilesHi;
                atomic_uint flatCount;
                atomic_uint crispYCount;
                atomic_uint sharpFlatChroma;
                atomic_uint hasNarrowStrokes;
                atomic_uint dirtyFlatCount;
                atomic_uint dirtyCrispYCount;
                atomic_uint dirtySharpFlatChroma;
                atomic_uint dirtyHasNarrowStrokes;
                uint fpLo;
                uint fpHi;
            };
            struct StripInfoRO {
                uint rawChanged;
                uint changed;
                uint changedTilesLo;
                uint changedTilesHi;
                uint flatCount;
                uint crispYCount;
                uint sharpFlatChroma;
                uint hasNarrowStrokes;
                uint dirtyFlatCount;
                uint dirtyCrispYCount;
                uint dirtySharpFlatChroma;
                uint dirtyHasNarrowStrokes;
                uint fpLo;
                uint fpHi;
            };
            struct CacheMeta { uint valid; uint fpLo; uint fpHi; uint pad; };
            struct MotionVote { int dx; int dy; };
            struct MotionHint { int hintX; int hintY; int movedX; int movedY; };
            struct MotionPlan {
                int dx;
                int dy;
                uint movedLo;
                uint movedHi;
                uint dirtyLo;
                uint dirtyHi;
                uint dirtyCount;
                uint route;
                uint residualOffset;
                uint pad0;
                uint pad1;
                uint pad2;
            };
            struct IndirectSlot { uint x; uint y; uint z; uint pad; };
            struct DispatchLists {
                uint classifyStrips[45];
                uint motionStrips[45];
                uint refCopyStrips[45];
                uint rankStrips[45];
                uint photoStrips[45];
                uint chromaStrips[45];
                uint compactStrips[45];
            };
            struct WirePackPlan {
                uint packed;
                uint totalBytes;
                uint changedCount;
                uint pad;
                uint stripOffset[45];
                uint stripSize[45];
                uint packedStrips[45];
            };
            struct FrameParams {
                uint hasPrev;
                uint depth8;
                uint motionCopies;
                uint photoEnabled;
                uint photoRank;
                uint chromaEnabled;
                uint predict420;
                uint mergeChroma;
                uint chromaTiles;
                uint qualityMode;
                uint writeRawPrev;
                uint cacheCount;
                uint lastMaskLo;
                uint lastMaskHi;
                uint forceLo;
                uint forceHi;
                uint prevChromaLo;
                uint prevChromaHi;
                uint eligibleStashLo;
                uint eligibleStashHi;
                uint frameNumLo;
                uint frameNumHi;
                uint wireSlabCap;
                uint guessCount;
                int guess0X;
                int guess0Y;
                int guess1X;
                int guess1Y;
                int guess2X;
                int guess2Y;
                uint pad0;
                uint pad1;
            };

            static inline bool bit45(uint lo, uint hi, uint s) {
                return ((s < 32u ? lo : hi) & (1u << (s & 31u))) != 0u;
            }
            static inline bool bit40(uint lo, uint hi, uint col) {
                return ((col < 32u ? lo : hi) & (1u << (col & 31u))) != 0u;
            }
            static inline uint nth_set_bit(uint lo, uint hi, uint n) {
                uint loCnt = popcount(lo);
                uint mask = (n < loCnt) ? lo : hi;
                uint rem  = (n < loCnt) ? n : (n - loCnt);
                uint base = (n < loCnt) ? 0u : 32u;
                for (uint k = 0u; k < rem; k++) mask &= mask - 1u;
                return base + ctz(mask);
            }

            static inline void extract_rgb8(uint px, bool depth8, thread int &r, thread int &g, thread int &b) {
                if (depth8) {
                    r = int((px >> 16u) & 0xFFu);
                    g = int((px >> 8u) & 0xFFu);
                    b = int(px & 0xFFu);
                } else {
                    r = int((px >> 22u) & 0xFFu);
                    g = int((px >> 12u) & 0xFFu);
                    b = int((px >> 2u) & 0xFFu);
                }
            }

            static inline int3 rgb_to_ycocg(uint px, bool depth8) {
                int r, g, b;
                extract_rgb8(px, depth8, r, g, b);
                int y  = (r + 2 * g + b + 2) >> 2;
                int co = (r - b + 256) >> 1;
                int cg = (2 * g - r - b + 512) >> 2;
                return int3(y, co, cg);
            }

            static inline uint pack_rgb_px(int r, int g, int b, bool depth8) {
                uint ur = uint(clamp(r, 0, 255));
                uint ug = uint(clamp(g, 0, 255));
                uint ub = uint(clamp(b, 0, 255));
                if (depth8) {
                    return 0xFF000000u | (ur << 16u) | (ug << 8u) | ub;
                }
                uint r10 = (ur << 2u) | (ur >> 6u);
                uint g10 = (ug << 2u) | (ug >> 6u);
                uint b10 = (ub << 2u) | (ub >> 6u);
                return 0xC0000000u | (r10 << 20u) | (g10 << 10u) | b10;
            }

            static inline uint ycocg_to_px(uint Y, uint Co, uint Cg, bool depth8) {
                int y  = int(Y);
                int co = int(Co) - 128;
                int cg = int(Cg) - 128;
                int t  = y - cg;
                return pack_rgb_px(t + co, y + cg, t - co, depth8);
            }

            static inline int color_err(uint a, uint b, bool depth8) {
                if (a == b) return 0;
                if (depth8) {
                    int db = abs(int(a & 0xFFu) - int(b & 0xFFu));
                    int dg = abs(int((a >> 8u) & 0xFFu) - int((b >> 8u) & 0xFFu));
                    int dr = abs(int((a >> 16u) & 0xFFu) - int((b >> 16u) & 0xFFu));
                    return min(128, (dr + dg + db) * 4);
                }
                int db = abs(int(a & 1023u) - int(b & 1023u));
                int dg = abs(int((a >> 10u) & 1023u) - int((b >> 10u) & 1023u));
                int dr = abs(int((a >> 20u) & 1023u) - int((b >> 20u) & 1023u));
                return min(128, dr + dg + db);
            }

            // ---- Field arithmetic matching CRetinaPhoto/retina_photo.c verbatim ----
            static inline uint sub10(uint a, uint b) { return ((a | 0xA0080200u) - (b & 0x5FF7FDFFu)) ^ ((a ^ ~b) & 0xA0080200u); }
            static inline uint add10(uint a, uint b) { return ((a & 0x5FF7FDFFu) + (b & 0x5FF7FDFFu)) ^ ((a ^ b) & 0xA0080200u); }
            static inline uint sub8(uint a, uint b)  { return ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u); }
            static inline uint zig8(uint v)          { return ((v << 1u) & 0xFEFEFEFEu) ^ (((v >> 7u) & 0x01010101u) * 0xFFu); }
            static inline uint fold8(uint d, uint m) { uint g = (d >> 8u) & 0xFFu; return sub8(d, (g | (g << 16u)) & m); }
            static inline uint split10(uint d, uint m10) {
                uint t = add10(d, 0x00200802u);
                uint x = (t ^ 0x00200802u) & 0x00300C03u;
                uint ez = ((x & 0x00100401u) << 1u) ^ (((x >> 1u) & 0x00100401u) * 3u);
                uint q = (t >> 2u) & 0x0FF3FCFFu;
                uint g = (q >> 10u) & 0xFFu;
                q = ((q | 0x10040100u) - ((g | (g << 20u)) & m10)) & 0x0FF3FCFFu;
                uint zq = ((q << 1u) & 0x0FE3F8FEu) ^ (((q >> 7u) & 0x00100401u) * 0xFFu);
                return (zq << 2u) | ez | (d & 0xC0000000u);
            }

            static inline uint nonzero_byte_mask_u32(uint v) {
                return ((v & 0x000000FFu) != 0u ? 1u : 0u)
                     | ((v & 0x0000FF00u) != 0u ? 2u : 0u)
                     | ((v & 0x00FF0000u) != 0u ? 4u : 0u)
                     | ((v & 0xFF000000u) != 0u ? 8u : 0u);
            }

            static inline void merge_similar_chroma(thread uint& left, thread uint& right) {
                if (max(left, right) - min(left, right) <= 2u) {
                    uint midpoint = (left + right + 1u) >> 1u;
                    left = midpoint;
                    right = midpoint;
                }
            }

            static inline void code_planes_tg(
                threadgroup uint planes[32][64],
                threadgroup uint *planeSizes,
                threadgroup uint *planeGMasks,
                threadgroup uint *planeRaw,
                threadgroup uint *planeOffsets,
                device uchar *dstBlock,
                device uint *outBlockSize,
                uint sgId,
                uint lane
            ) {
                uint mSaved[4];
                uint gBytesSaved[4];
                for (uint iter = 0u; iter < 4u; iter++) {
                    uint p = sgId + iter * 8u;
                    uint wLo = planes[p][2u * lane];
                    uint wHi = planes[p][2u * lane + 1u];
                    uint m = nonzero_byte_mask_u32(wLo) | (nonzero_byte_mask_u32(wHi) << 4u);
                    uint gBytes = (m != 0u) ? (1u + popcount(m)) : 0u;
                    mSaved[iter] = m;
                    gBytesSaved[iter] = gBytes;
                    uint gMask = uint(static_cast<simd_vote::vote_t>(simd_ballot(m != 0u)));
                    uint sparseSize = 4u + simd_sum(gBytes);
                    if (lane == 0u) {
                        uint isRaw = (gMask != 0u && sparseSize >= 256u) ? 1u : 0u;
                        planeGMasks[p] = gMask;
                        planeRaw[p] = isRaw;
                        planeSizes[p] = (gMask == 0u) ? 0u : (isRaw != 0u ? 256u : sparseSize);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sgId == 0u) {
                    uint sz = planeSizes[lane];
                    uint isPresent = (sz != 0u) ? 1u : 0u;
                    uint isRaw = planeRaw[lane];
                    uint presentMask = uint(static_cast<simd_vote::vote_t>(simd_ballot(isPresent != 0u)));
                    uint rawMask = uint(static_cast<simd_vote::vote_t>(simd_ballot(isRaw != 0u)));
                    uint off = 8u + simd_prefix_exclusive_sum(sz);
                    uint total = 8u + simd_sum(sz);
                    planeOffsets[lane] = off;
                    if (lane == 0u) {
                        *(reinterpret_cast<device uint*>(dstBlock)) = presentMask;
                        *(reinterpret_cast<device uint*>(dstBlock + 4u)) = rawMask;
                        *outBlockSize = total;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint iter = 0u; iter < 4u; iter++) {
                    uint p = sgId + iter * 8u;
                    uint gMask = planeGMasks[p];
                    if (gMask == 0u) continue;
                    device uchar *pDst = dstBlock + planeOffsets[p];
                    uint wLo = planes[p][2u * lane];
                    uint wHi = planes[p][2u * lane + 1u];
                    if (planeRaw[p] != 0u) {
                        uint base = lane * 8u;
                        *reinterpret_cast<device packed_uchar4 *>(pDst + base) = packed_uchar4(
                            uchar(wLo & 0xFFu), uchar((wLo >> 8u) & 0xFFu),
                            uchar((wLo >> 16u) & 0xFFu), uchar((wLo >> 24u) & 0xFFu));
                        *reinterpret_cast<device packed_uchar4 *>(pDst + base + 4u) = packed_uchar4(
                            uchar(wHi & 0xFFu), uchar((wHi >> 8u) & 0xFFu),
                            uchar((wHi >> 16u) & 0xFFu), uchar((wHi >> 24u) & 0xFFu));
                    } else {
                        if (lane == 0u) {
                            *reinterpret_cast<device packed_uchar4 *>(pDst) = packed_uchar4(
                                uchar(gMask & 0xFFu), uchar((gMask >> 8u) & 0xFFu),
                                uchar((gMask >> 16u) & 0xFFu), uchar((gMask >> 24u) & 0xFFu));
                        }
                        uint m = mSaved[iter];
                        uint localOff = 4u + simd_prefix_exclusive_sum(gBytesSaved[iter]);
                        if (m != 0u) {
                            device uchar *o = pDst + localOff;
                            *o++ = uchar(m);
                            if (m & 1u)   *o++ = uchar(wLo & 0xFFu);
                            if (m & 2u)   *o++ = uchar((wLo >> 8u) & 0xFFu);
                            if (m & 4u)   *o++ = uchar((wLo >> 16u) & 0xFFu);
                            if (m & 8u)   *o++ = uchar((wLo >> 24u) & 0xFFu);
                            if (m & 16u)  *o++ = uchar(wHi & 0xFFu);
                            if (m & 32u)  *o++ = uchar((wHi >> 8u) & 0xFFu);
                            if (m & 64u)  *o++ = uchar((wHi >> 16u) & 0xFFu);
                            if (m & 128u) *o++ = uchar((wHi >> 24u) & 0xFFu);
                        }
                    }
                }
            }

            // =========================================================================
            // 1. Ultra-fast Tile-Early-Exit Diff + exact 1800-tile equality (+ forced refresh mask)
            // Grid: (40, 45, 1) TGs (1 SIMD group of 32 lanes per 128x64 tile).
            // Exits on the first differing row -> up to 64x less DRAM traffic on scrolling & video!
            // =========================================================================
            kernel void enc_diff_tiles(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const uint4 *diffSrc [[buffer(0)]],
                device StripInfo *info [[buffer(1)]],
                constant FrameParams &params [[buffer(2)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint tileCol = tgid.x;
                uint s = tgid.y;
                if (tileCol >= TILES || s >= STRIPS) return;

                bool anyDiff = false;
                if (params.hasPrev == 0u) {
                    anyDiff = true;
                } else {
                    uint top = s * ROWS;
                    uint x = tileCol * 128u + lane * 4u;
                    uint x4 = tileCol * 32u + lane;
                    for (uint r = 0u; r < ROWS; r++) {
                        uint y = top + r;
                        uint4 w = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                        cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                        if (simd_any(any(w != diffSrc[y * 1280u + x4]))) {
                            anyDiff = true;
                            break;
                        }
                    }
                }
                if (lane == 0u) {
                    bool forced = bit45(params.forceLo, params.forceHi, s);
                    if (anyDiff || forced) {
                        if (anyDiff) atomic_store_explicit(&info[s].rawChanged, 1u, memory_order_relaxed);
                        atomic_store_explicit(&info[s].changed, 1u, memory_order_relaxed);
                        if (tileCol < 32u) {
                            atomic_fetch_or_explicit(&info[s].changedTilesLo, 1u << tileCol, memory_order_relaxed);
                        } else {
                            atomic_fetch_or_explicit(&info[s].changedTilesHi, 1u << (tileCol - 32u), memory_order_relaxed);
                        }
                    }
                }
            }

            // 1B. Vectorized rgba32Uint (1280 x 2880) variant of enc_diff_tiles: 1 texture read per 4 pixels (~30% faster).
            kernel void enc_diff_tiles_vec4(
                texture2d<uint, access::read> cur4 [[texture(0)]],
                device const uint4 *diffSrc [[buffer(0)]],
                device StripInfo *info [[buffer(1)]],
                constant FrameParams &params [[buffer(2)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint tileCol = tgid.x;
                uint s = tgid.y;
                if (tileCol >= TILES || s >= STRIPS) return;

                bool anyDiff = false;
                if (params.hasPrev == 0u) {
                    anyDiff = true;
                } else {
                    uint top = s * ROWS;
                    uint x4 = tileCol * 32u + lane;
                    for (uint r = 0u; r < ROWS; r++) {
                        uint y = top + r;
                        uint4 w = cur4.read(uint2(x4, y));
                        if (simd_any(any(w != diffSrc[y * 1280u + x4]))) {
                            anyDiff = true;
                            break;
                        }
                    }
                }
                if (lane == 0u) {
                    bool forced = bit45(params.forceLo, params.forceHi, s);
                    if (anyDiff || forced) {
                        if (anyDiff) atomic_store_explicit(&info[s].rawChanged, 1u, memory_order_relaxed);
                        atomic_store_explicit(&info[s].changed, 1u, memory_order_relaxed);
                        if (tileCol < 32u) {
                            atomic_fetch_or_explicit(&info[s].changedTilesLo, 1u << tileCol, memory_order_relaxed);
                        } else {
                            atomic_fetch_or_explicit(&info[s].changedTilesHi, 1u << (tileCol - 32u), memory_order_relaxed);
                        }
                    }
                }
            }

            // =========================================================================
            // 2. Exact 64-bit RetinaStripCache.fingerprint on GPU
            // =========================================================================
            kernel void enc_fingerprint(
                texture2d<uint, access::read> cur [[texture(0)]],
                device StripInfoRO *info [[buffer(0)]],
                constant FrameParams &params [[buffer(1)]],
                uint s [[thread_position_in_grid]]
            ) {
                if (s >= STRIPS || params.cacheCount == 0u || info[s].changed == 0u) return;
                ulong h0 = 0x9E3779B97F4A7C15ul;
                ulong h1 = 0xBF58476D1CE4E5B9ul;
                ulong h2 = 0x94D049BB133111EBul;
                ulong h3 = 0xD6E8FEB86659FD93ul;
                uint top = s * ROWS;
                for (uint row = 0u; row < ROWS; row++) {
                    uint y = top + row;
                    uint startPx = ((row * 37u) % 160u) * 2u;
                    for (uint k = 0u; k < 16u; k += 4u) {
                        uint px = startPx + k * 20u;
                        ulong v0 = ulong(cur.read(uint2(px, y)).r) | (ulong(cur.read(uint2(px + 1u, y)).r) << 32ul);
                        ulong v1 = ulong(cur.read(uint2(px + 320u, y)).r) | (ulong(cur.read(uint2(px + 321u, y)).r) << 32ul);
                        ulong v2 = ulong(cur.read(uint2(px + 640u, y)).r) | (ulong(cur.read(uint2(px + 641u, y)).r) << 32ul);
                        ulong v3 = ulong(cur.read(uint2(px + 960u, y)).r) | (ulong(cur.read(uint2(px + 961u, y)).r) << 32ul);
                        h0 = (h0 ^ v0) * 0x9E3779B185EBCA87ul;
                        h1 = (h1 ^ v1) * 0xC2B2AE3D27D4EB4Ful;
                        h2 = (h2 ^ v2) * 0x165667B19E3779F9ul;
                        h3 = (h3 ^ v3) * 0x85EBCA77C2B2AE63ul;
                    }
                }
                ulong h = (h0 ^ (h1 >> 27ul)) ^ ((h2 << 13ul) ^ (h3 >> 31ul));
                h ^= h >> 30ul; h *= 0xBF58476D1CE4E5B9ul;
                h ^= h >> 27ul; h *= 0x94D049BB133111EBul;
                h ^= h >> 31ul;
                info[s].fpLo = uint(h & 0xFFFFFFFFul);
                info[s].fpHi = uint(h >> 32ul);
            }

            // =========================================================================
            // 3. GPU Strip-Cache REUSE exact match (45 TGs x 128 threads)
            // =========================================================================
            kernel void enc_cache_match(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const StripInfoRO *info [[buffer(0)]],
                device const CacheMeta *cacheMeta [[buffer(1)]],
                device const uint4 *cacheStorage [[buffer(2)]],
                device int *reuseSlots [[buffer(3)]],
                constant FrameParams &params [[buffer(4)]],
                uint s [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]]
            ) {
                if (s >= STRIPS) return;
                if (params.hasPrev == 0u || params.cacheCount == 0u || info[s].changed == 0u) {
                    if (tid == 0u) reuseSlots[s] = -1;
                    return;
                }
                threadgroup atomic_uint matchMask[4];
                if (tid < 4u) atomic_store_explicit(&matchMask[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint fpLo = info[s].fpLo, fpHi = info[s].fpHi;
                if (tid < params.cacheCount) {
                    CacheMeta m = cacheMeta[tid];
                    if (m.valid != 0u && m.fpLo == fpLo && m.fpHi == fpHi) {
                        atomic_fetch_or_explicit(&matchMask[tid >> 5u], 1u << (tid & 31u), memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint m0 = atomic_load_explicit(&matchMask[0], memory_order_relaxed);
                uint m1 = atomic_load_explicit(&matchMask[1], memory_order_relaxed);
                uint m2 = atomic_load_explicit(&matchMask[2], memory_order_relaxed);
                uint m3 = atomic_load_explicit(&matchMask[3], memory_order_relaxed);
                if ((m0 | m1 | m2 | m3) == 0u) {
                    if (tid == 0u) reuseSlots[s] = -1;
                    return;
                }

                threadgroup atomic_uint mismatch;
                uint top = s * ROWS;
                uint masks[4] = { m0, m1, m2, m3 };
                for (uint w = 0u; w < 4u; w++) {
                    uint bits = masks[w];
                    while (bits != 0u) {
                        uint b = ctz(bits);
                        bits &= bits - 1u;
                        uint slot = w * 32u + b;
                        if (tid == 0u) atomic_store_explicit(&mismatch, 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        device const uint4 *slotPtr = cacheStorage + slot * STRIP_UINT4S;
                        for (uint row = 0u; row < ROWS; row++) {
                            if (atomic_load_explicit(&mismatch, memory_order_relaxed) != 0u) break;
                            uint y = top + row;
                            uint rowOff4 = row * 1280u;
                            for (uint x4 = tid; x4 < 1280u; x4 += 128u) {
                                uint x = x4 * 4u;
                                uint4 c4 = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                                 cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                                if (any(c4 != slotPtr[rowOff4 + x4])) {
                                    atomic_store_explicit(&mismatch, 1u, memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (atomic_load_explicit(&mismatch, memory_order_relaxed) == 0u) {
                            if (tid == 0u) reuseSlots[s] = int(slot);
                            return;
                        }
                    }
                }
                if (tid == 0u) reuseSlots[s] = -1;
            }

            // =========================================================================
            // 4. Parallel Motion Search with `recentScrolls` Fast-Path
            // =========================================================================
            kernel void enc_motion_search(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const uint *prev [[buffer(0)]],
                device const uint *diffSrc [[buffer(1)]],
                device const StripInfoRO *info [[buffer(2)]],
                device const int *reuseSlots [[buffer(3)]],
                device const uint *skipMotion [[buffer(4)]],
                device MotionVote *votes [[buffer(5)]],
                constant FrameParams &params [[buffer(6)]],
                uint s [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                if (s >= STRIPS) return;
                bool forced = bit45(params.forceLo, params.forceHi, s);
                if (params.hasPrev == 0u || params.motionCopies == 0u || info[s].changed == 0u
                    || reuseSlots[s] >= 0 || skipMotion[s] != 0u || forced) {
                    if (tid == 0u) votes[s] = { 0, 0 };
                    return;
                }
                bool d8 = params.depth8 != 0u;
                bool useDiffSrc = (params.chromaEnabled != 0u && params.qualityMode != 0u);
                device const uint *refSrc = useDiffSrc ? diffSrc : prev;
                uint top = s * ROWS;

                threadgroup uint aX[160];
                threadgroup uint aY[160];
                threadgroup uint aV[160];
                threadgroup atomic_uint aCount;
                threadgroup atomic_uint statCost;
                if (tid == 0u) {
                    atomic_store_explicit(&aCount, 0u, memory_order_relaxed);
                    atomic_store_explicit(&statCost, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < 160u) {
                    uint col = tid >> 2u;
                    uint pt = tid & 3u;
                    uint pxOff = (pt == 0u) ? 29u : (pt == 1u ? 77u : (pt == 2u ? 49u : 105u));
                    uint pyOff = (pt == 0u) ? 9u  : (pt == 1u ? 24u : (pt == 2u ? 41u : 54u));
                    uint x = col * 128u + pxOff;
                    uint y = top + pyOff;
                    uint v = cur.read(uint2(x, y)).r;
                    int err = color_err(v, refSrc[y * W + x], d8);
                    if (err > 0) {
                        uint idx = atomic_fetch_add_explicit(&aCount, 1u, memory_order_relaxed);
                        aX[idx] = x;
                        aY[idx] = y;
                        aV[idx] = v;
                        atomic_fetch_add_explicit(&statCost, uint(err), memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint nAnchors = atomic_load_explicit(&aCount, memory_order_relaxed);
                uint stationary = atomic_load_explicit(&statCost, memory_order_relaxed);
                if (nAnchors == 0u) {
                    if (tid == 0u) votes[s] = { 0, 0 };
                    return;
                }

                threadgroup uint tgGuessCost;
                threadgroup int tgGuessX, tgGuessY;
                if (tid == 0u) {
                    tgGuessCost = stationary;
                    tgGuessX = 0;
                    tgGuessY = 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sgId == 0u && params.guessCount > 0u) {
                    int gx[3] = { params.guess0X, params.guess1X, params.guess2X };
                    int gy[3] = { params.guess0Y, params.guess1Y, params.guess2Y };
                    uint bestC = stationary;
                    int bestX = 0, bestY = 0;
                    for (uint gi = 0u; gi < params.guessCount && gi < 3u; gi++) {
                        int ox = gx[gi], oy = gy[gi];
                        if ((ox == 0 && oy == 0) || int(top) + oy < 0 || int(top) + oy + int(ROWS) > int(H)) continue;
                        uint localCost = 0u;
                        for (uint a = lane; a < nAnchors; a += 32u) {
                            int sx = int(aX[a]) + ox;
                            if (sx < 0 || sx >= int(W)) {
                                localCost += 128u;
                            } else {
                                uint pv = refSrc[uint(int(aY[a]) + oy) * W + uint(sx)];
                                localCost += uint(color_err(aV[a], pv, d8));
                            }
                        }
                        uint totalCost = simd_sum(localCost);
                        if (totalCost < bestC) {
                            bestC = totalCost;
                            bestX = ox;
                            bestY = oy;
                            if (bestC == 0u) break;
                        }
                    }
                    if (lane == 0u) {
                        tgGuessCost = bestC;
                        tgGuessX = bestX;
                        tgGuessY = bestY;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tgGuessCost == 0u && (tgGuessX != 0 || tgGuessY != 0)) {
                    if (tid == 0u) votes[s] = { tgGuessX, tgGuessY };
                    return;
                }

                uint bestPack = (tgGuessCost << 10u) | 1023u;
                for (uint pass = 0u; pass < 2u; pass++) {
                    uint k = tid + pass * 256u;
                    int n = int((k >> 2u) + 1u);
                    uint dir = k & 3u;
                    int ox = (dir == 2u) ? n : ((dir == 3u) ? -n : 0);
                    int oy = (dir == 0u) ? n : ((dir == 1u) ? -n : 0);
                    if (int(top) + oy < 0 || int(top) + oy + int(ROWS) > int(H)) continue;
                    uint cost = 0u;
                    uint stop = bestPack >> 10u;
                    for (uint a = 0u; a < nAnchors; a++) {
                        int sx = int(aX[a]) + ox;
                        if (sx < 0 || sx >= int(W)) {
                            cost += 128u;
                        } else {
                            uint pv = refSrc[uint(int(aY[a]) + oy) * W + uint(sx)];
                            cost += uint(color_err(aV[a], pv, d8));
                        }
                        if (cost >= stop) { cost = 0xFFFFFu; break; }
                    }
                    if (cost < stop) {
                        uint pack = (cost << 10u) | k;
                        if (pack < bestPack) bestPack = pack;
                    }
                }

                threadgroup uint red[256];
                red[tid] = bestPack;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride) red[tid] = min(red[tid], red[tid + stride]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (tid == 0u) {
                    uint win = red[0];
                    uint bestCost = win >> 10u;
                    uint k = win & 1023u;
                    if (k < 512u && bestCost * 10u <= stationary * 9u) {
                        int n = int((k >> 2u) + 1u);
                        uint dir = k & 3u;
                        int ox = (dir == 2u) ? n : ((dir == 3u) ? -n : 0);
                        int oy = (dir == 0u) ? n : ((dir == 1u) ? -n : 0);
                        votes[s] = { ox, oy };
                    } else if ((tgGuessX != 0 || tgGuessY != 0) && tgGuessCost * 10u <= stationary * 9u) {
                        votes[s] = { tgGuessX, tgGuessY };
                    } else {
                        votes[s] = { 0, 0 };
                    }
                }
            }

            // =========================================================================
            // 5. GPU Frame-Wide Majority Scroll Vote
            // =========================================================================
            kernel void enc_motion_hint(
                device const StripInfoRO *info [[buffer(0)]],
                device const int *reuseSlots [[buffer(1)]],
                device const MotionVote *votes [[buffer(2)]],
                device MotionHint *hintOut [[buffer(3)]],
                constant FrameParams &params [[buffer(4)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid != 0u) return;
                if (params.hasPrev == 0u || params.motionCopies == 0u) {
                    hintOut[0] = { 0, 0, 0, 0 };
                    return;
                }
                int cx[45], cy[45];
                uint cn[45];
                uint numUnique = 0u;
                uint changedCnt = 0u;
                int firstX = 0, firstY = 0;
                bool hasFirst = false;

                for (uint s = 0u; s < STRIPS; s++) {
                    if (info[s].changed == 0u) continue;
                    changedCnt++;
                    if (reuseSlots[s] >= 0) continue;
                    int vx = votes[s].dx, vy = votes[s].dy;
                    if (vx == 0 && vy == 0) continue;
                    if (!hasFirst) { firstX = vx; firstY = vy; hasFirst = true; }
                    bool found = false;
                    for (uint k = 0u; k < numUnique; k++) {
                        if (cx[k] == vx && cy[k] == vy) { cn[k]++; found = true; break; }
                    }
                    if (!found) {
                        cx[numUnique] = vx; cy[numUnique] = vy; cn[numUnique] = 1u; numUnique++;
                    }
                }
                int hx = 0, hy = 0;
                if (changedCnt > 1u && numUnique > 0u) {
                    uint bestN = 0u;
                    int bestX = 0, bestY = 0;
                    for (uint k = 0u; k < numUnique; k++) {
                        uint n = cn[k];
                        if (bestN == 0u || n > bestN || (n == bestN && (abs(cx[k]) + abs(cy[k]) < abs(bestX) + abs(bestY)))) {
                            bestN = n; bestX = cx[k]; bestY = cy[k];
                        }
                    }
                    if (bestN >= 2u) { hx = bestX; hy = bestY; }
                }
                int mx = (hx != 0 || hy != 0) ? hx : (hasFirst ? firstX : 0);
                int my = (hx != 0 || hy != 0) ? hy : (hasFirst ? firstY : 0);
                hintOut[0] = { hx, hy, mx, my };
            }

            // =========================================================================
            // 6. Shifted-exact evaluation + PARALLEL 40-tile `tile_use_offset`
            // =========================================================================
            static inline bool tile_matches_shifted(
                texture2d<uint, access::read> cur,
                device const uint *src,
                uint top, uint col, int ox, int oy, uint lane
            ) {
                int xBase = int(col * 128u);
                if (xBase + ox < 0 || xBase + ox + 128 > int(W)) return false;
                if (int(top) + oy < 0 || int(top) + oy + int(ROWS) > int(H)) return false;
                uint x = uint(xBase) + lane * 4u;
                uint sx = uint(xBase + ox) + lane * 4u;
                for (uint r = 0u; r < ROWS; r++) {
                    uint y = top + r;
                    uint sy = uint(int(y) + oy);
                    uint basePrev = sy * W + sx;
                    uint4 c4 = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                     cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                    uint4 p4 = uint4(src[basePrev], src[basePrev + 1u], src[basePrev + 2u], src[basePrev + 3u]);
                    if (simd_any(any(c4 != p4))) return false;
                }
                return true;
            }

            static inline bool tile_use_offset(
                texture2d<uint, access::read> cur,
                device const uint *prev,
                uint top, uint col, int ox, int oy, bool d8
            ) {
                int left = int(col * 128u);
                if ((ox == 0 && oy == 0) || left + ox < 0 || left + ox + 128 > int(W)) return false;
                if (int(top) + oy < 0 || int(top) + oy + int(ROWS) > int(H)) return false;
                int score = 0;
                const uint ys[3] = { 3u, 31u, 60u };
                const uint xs[3] = { 7u, 61u, 119u };
                for (uint iy = 0u; iy < 3u; iy++) {
                    uint y = top + ys[iy];
                    uint sy = uint(int(y) + oy);
                    for (uint ix = 0u; ix < 3u; ix++) {
                        uint x = uint(left) + xs[ix];
                        uint sx = uint(int(x) + ox);
                        uint p = cur.read(uint2(x, y)).r;
                        uint old = prev[y * W + x];
                        uint mov = prev[sy * W + sx];
                        score += color_err(p, old, d8) - color_err(p, mov, d8);
                    }
                }
                return score > 0;
            }

            kernel void enc_motion_eval(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const uint *prev [[buffer(0)]],
                device const uint *diffSrc [[buffer(1)]],
                device const StripInfoRO *info [[buffer(2)]],
                device const MotionVote *votes [[buffer(3)]],
                device const MotionHint *hintIn [[buffer(4)]],
                device const int *reuseSlots [[buffer(5)]],
                device MotionPlan *plans [[buffer(6)]],
                constant FrameParams &params [[buffer(7)]],
                uint s [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                if (s >= STRIPS) return;
                bool forced = bit45(params.forceLo, params.forceHi, s);
                if (info[s].changed == 0u || reuseSlots[s] >= 0 || params.hasPrev == 0u
                    || params.motionCopies == 0u || forced) {
                    if (tid == 0u) {
                        plans[s] = { 0, 0, 0u, 0u, 0xFFFFFFFFu, 0xFFu, TILES, 0u, 0u, 0u, 0u, 0u };
                    }
                    return;
                }

                uint top = s * ROWS;
                int vx = votes[s].dx, vy = votes[s].dy;
                int hx = hintIn[0].hintX, hy = hintIn[0].hintY;
                bool hasVote = (vx != 0 || vy != 0);
                bool hasHint = (hx != 0 || hy != 0) && (hx != vx || hy != vy)
                               && (int(top) + hy >= 0) && (int(top) + hy + int(ROWS) <= int(H));
                bool useDiffSrc = (params.chromaEnabled != 0u && params.qualityMode != 0u);
                device const uint *shiftSrc = useDiffSrc ? diffSrc : prev;

                threadgroup atomic_uint vLo, vHi, hLo, hHi;
                if (tid == 0u) {
                    atomic_store_explicit(&vLo, 0u, memory_order_relaxed);
                    atomic_store_explicit(&vHi, 0u, memory_order_relaxed);
                    atomic_store_explicit(&hLo, 0u, memory_order_relaxed);
                    atomic_store_explicit(&hHi, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint col = sgId; col < TILES; col += 4u) {
                    if (hasVote && tile_matches_shifted(cur, shiftSrc, top, col, vx, vy, lane)) {
                        if (lane == 0u) {
                            if (col < 32u) atomic_fetch_or_explicit(&vLo, 1u << col, memory_order_relaxed);
                            else atomic_fetch_or_explicit(&vHi, 1u << (col - 32u), memory_order_relaxed);
                        }
                    }
                    if (hasHint && tile_matches_shifted(cur, shiftSrc, top, col, hx, hy, lane)) {
                        if (lane == 0u) {
                            if (col < 32u) atomic_fetch_or_explicit(&hLo, 1u << col, memory_order_relaxed);
                            else atomic_fetch_or_explicit(&hHi, 1u << (col - 32u), memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup int tgOx, tgOy;
                threadgroup uint tgDirtyLo, tgDirtyHi, tgDirtyCnt;
                threadgroup atomic_uint tgMovedLo, tgMovedHi;
                if (tid == 0u) {
                    uint svLo = atomic_load_explicit(&vLo, memory_order_relaxed);
                    uint svHi = atomic_load_explicit(&vHi, memory_order_relaxed);
                    uint shLo = atomic_load_explicit(&hLo, memory_order_relaxed);
                    uint shHi = atomic_load_explicit(&hHi, memory_order_relaxed);
                    uint vCnt = popcount(svLo) + popcount(svHi);
                    uint hCnt = popcount(shLo) + popcount(shHi);

                    int ox = vx, oy = vy;
                    uint shiftLo = svLo, shiftHi = svHi;
                    if (hasHint && hCnt > vCnt) {
                        ox = hx; oy = hy;
                        shiftLo = shLo; shiftHi = shHi;
                    }

                    uint statLo = (~info[s].changedTilesLo) & ~shiftLo;
                    uint statHi = ((~info[s].changedTilesHi) & 0xFFu) & ~shiftHi;
                    uint cleanLo = shiftLo | statLo;
                    uint cleanHi = shiftHi | statHi;
                    uint dirtyLo = ~cleanLo;
                    uint dirtyHi = (~cleanHi) & 0xFFu;
                    tgOx = ox; tgOy = oy;
                    tgDirtyLo = dirtyLo; tgDirtyHi = dirtyHi;
                    tgDirtyCnt = popcount(dirtyLo) + popcount(dirtyHi);
                    atomic_store_explicit(&tgMovedLo, shiftLo, memory_order_relaxed);
                    atomic_store_explicit(&tgMovedHi, shiftHi, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int ox = tgOx, oy = tgOy;
                if ((ox != 0 || oy != 0) && tid < TILES) {
                    uint col = tid;
                    uint bit = 1u << (col & 31u);
                    bool isDirty = ((col < 32u ? tgDirtyLo : tgDirtyHi) & bit) != 0u;
                    if (isDirty && tile_use_offset(cur, prev, top, col, ox, oy, params.depth8 != 0u)) {
                        if (col < 32u) atomic_fetch_or_explicit(&tgMovedLo, bit, memory_order_relaxed);
                        else atomic_fetch_or_explicit(&tgMovedHi, bit, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    uint movedLo = atomic_load_explicit(&tgMovedLo, memory_order_relaxed);
                    uint movedHi = atomic_load_explicit(&tgMovedHi, memory_order_relaxed);
                    if (movedLo == 0u && movedHi == 0u) { ox = 0; oy = 0; }
                    plans[s] = { ox, oy, movedLo, movedHi, tgDirtyLo, tgDirtyHi, tgDirtyCnt, 0u, 0u, 0u, 0u, 0u };
                }
            }

            // =========================================================================
            // 7A. Build compact strip list & indirect dispatch args for Smart Text Classifier
            // =========================================================================
            static inline bool is_small_stationary_video_ro(device const MotionPlan *plans, constant FrameParams &params, uint s) {
                uint movedAny = plans[s].movedLo | plans[s].movedHi;
                return params.chromaEnabled != 0u && params.chromaTiles != 0u && params.qualityMode != 0u
                    && !bit45(params.forceLo, params.forceHi, s)
                    && movedAny == 0u && plans[s].dirtyCount >= 4u && plans[s].dirtyCount <= 12u;
            }

            static inline bool needs_text_check_ro(device const StripInfoRO *info, device const int *reuseSlots,
                                                   device const MotionPlan *plans, constant FrameParams &params, uint s) {
                return info[s].changed != 0u
                    && reuseSlots[s] < 0
                    && (params.hasPrev == 0u || params.motionCopies == 0u || plans[s].dirtyCount > 12u
                        || is_small_stationary_video_ro(plans, params, s));
            }

            kernel void enc_classify_plan(
                device const StripInfoRO *info [[buffer(0)]],
                device const int *reuseSlots [[buffer(1)]],
                device const MotionPlan *plans [[buffer(2)]],
                device DispatchLists *lists [[buffer(3)]],
                device IndirectSlot *indArgs [[buffer(4)]],
                constant FrameParams &params [[buffer(5)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid != 0u) return;
                uint mLo = 0u, mHi = 0u;
                for (uint s = 0u; s < STRIPS; s++) {
                    if (!needs_text_check_ro(info, reuseSlots, plans, params, s)) continue;
                    // Include strip s AND its ±16px neighbors (s-1, s+1) for boundary-straddling glyph detection.
                    uint loS = (s > 0u) ? (s - 1u) : 0u;
                    uint hiS = (s + 1u < STRIPS) ? (s + 1u) : (STRIPS - 1u);
                    for (uint k = loS; k <= hiS; k++) {
                        if (k < 32u) mLo |= (1u << k); else mHi |= (1u << (k - 32u));
                    }
                }
                uint cnt = 0u;
                for (uint s = 0u; s < STRIPS; s++) {
                    if (bit45(mLo, mHi, s)) lists->classifyStrips[cnt++] = s;
                }
                indArgs[8] = { cnt > 0u ? 40u : 0u, cnt * 8u, cnt > 0u ? 1u : 0u, 0u };
            }

            // =========================================================================
            // 7B. Indirect Smart Sharp Text Classifier (full-strip + dirty-tile-only + ±16px halo)
            // Grid (indirect): (40, classifyCount * 8, 1), TG: (32, 4, 1).
            // =========================================================================
            static inline bool needs_text_check(device StripInfo *info, device const int *reuseSlots,
                                                device const MotionPlan *plans, constant FrameParams &params, uint s) {
                return atomic_load_explicit(&info[s].changed, memory_order_relaxed) != 0u
                    && reuseSlots[s] < 0
                    && (params.hasPrev == 0u || params.motionCopies == 0u || plans[s].dirtyCount > 12u
                        || is_small_stationary_video_ro(plans, params, s));
            }

            kernel void enc_classify_changed(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const uint *diffSrc [[buffer(0)]],
                device StripInfo *info [[buffer(1)]],
                device const int *reuseSlots [[buffer(2)]],
                device const MotionPlan *plans [[buffer(3)]],
                device const DispatchLists *lists [[buffer(4)]],
                constant FrameParams &params [[buffer(5)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint2 tid2 [[thread_position_in_threadgroup]]
            ) {
                uint s = lists->classifyStrips[tgid.y >> 3u];
                uint localRow = ((tgid.y & 7u) * 4u + tid2.y) * 2u;
                uint y = s * ROWS + localRow;
                uint lane = tid2.x;
                uint x = (tgid.x * 32u + lane) * 4u;

                uint neighbor = STRIPS;
                if (localRow < 16u && s > 0u) neighbor = s - 1u;
                if (localRow >= ROWS - 16u && s + 1u < STRIPS) neighbor = s + 1u;
                bool checkS = needs_text_check(info, reuseSlots, plans, params, s);
                bool checkN = (neighbor < STRIPS) && needs_text_check(info, reuseSlots, plans, params, neighbor);
                if (!checkS && !checkN) return;

                uint4 w = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                uint prevW = simd_shuffle_up(w.w, 1u);
                uint prevZ = simd_shuffle_up(w.z, 1u);
                uint nextX = simd_shuffle_down(w.x, 1u);
                uint left1 = (lane > 0u) ? prevW : ((x > 0u) ? cur.read(uint2(x - 1u, y)).r : w.x);
                uint left2 = (lane > 0u) ? prevZ : ((x > 1u) ? cur.read(uint2(x - 2u, y)).r : left1);
                uint right1 = (lane < 31u) ? nextX : ((x + 4u < W) ? cur.read(uint2(x + 4u, y)).r : w.w);

                // Track per-pixel changed state for dirty-tile window-border seam exclusion.
                bool chArr[7] = { true, true, true, true, true, true, true };
                if (params.hasPrev != 0u) {
                    uint rowBase = y * W;
                    uint4 dw = uint4(diffSrc[rowBase + x], diffSrc[rowBase + x + 1u],
                                     diffSrc[rowBase + x + 2u], diffSrc[rowBase + x + 3u]);
                    uint dPrevW = simd_shuffle_up(dw.w, 1u);
                    uint dPrevZ = simd_shuffle_up(dw.z, 1u);
                    uint dNextX = simd_shuffle_down(dw.x, 1u);
                    uint dL1 = (lane > 0u) ? dPrevW : ((x > 0u) ? diffSrc[rowBase + x - 1u] : dw.x);
                    uint dL2 = (lane > 0u) ? dPrevZ : ((x > 1u) ? diffSrc[rowBase + x - 2u] : dL1);
                    uint dR1 = (lane < 31u) ? dNextX : ((x + 4u < W) ? diffSrc[rowBase + x + 4u] : dw.w);
                    chArr[0] = (left2 != dL2);
                    chArr[1] = (left1 != dL1);
                    chArr[2] = (w.x != dw.x);
                    chArr[3] = (w.y != dw.y);
                    chArr[4] = (w.z != dw.z);
                    chArr[5] = (w.w != dw.w);
                    chArr[6] = (right1 != dR1);
                }

                bool d8 = params.depth8 != 0u;
                uint pxArr[7] = { left2, left1, w.x, w.y, w.z, w.w, right1 };
                int3 yc[7];
                for (int k = 0; k < 7; k++) yc[k] = rgb_to_ycocg(pxArr[k], d8);

                uint flat = 0u, crispY = 0u, sharpC = 0u, narrow = 0u;
                uint dCrispY = 0u, dSharpC = 0u;
                for (int k = 0; k < 4; k++) {
                    uint pxX = x + uint(k);
                    if (pxX == 0u) continue;
                    uint pPrev2 = pxArr[k];
                    uint pPrev  = pxArr[k + 1];
                    uint pCur   = pxArr[k + 2];
                    uint pNext  = pxArr[k + 3];
                    if (pCur == pPrev) flat++;
                    int3 cPrev2 = yc[k];
                    int3 cPrev  = yc[k + 1];
                    int3 cCur   = yc[k + 2];
                    bool isCrispY = (abs(cCur.x - cPrev.x) >= 32 && cPrev.x == cPrev2.x);
                    if (isCrispY) crispY++;
                    int dc = max(abs(cCur.y - cPrev.y), abs(cCur.z - cPrev.z));
                    bool isSharpC = (dc >= 16 && (pPrev == pPrev2 || pCur == pNext));
                    if (isSharpC) sharpC++;

                    // For dirty-tile classification: exclude the synthetic 1-pixel vertical seam where unchanged
                    // desktop pixels meet a moving video window; keep interior video edges AND unchanged colored UI!
                    bool c0 = chArr[k], c1 = chArr[k + 1], c2 = chArr[k + 2], c3 = chArr[k + 3];
                    bool allCh = c0 && c1 && c2 && c3;
                    bool allUn = !c0 && !c1 && !c2 && !c3;
                    if (isCrispY && (allCh || allUn)) dCrispY++;
                    if (isSharpC && (allCh || allUn)) dSharpC++;

                    int3 cNext = yc[k + 3];
                    int3 stroke = max(max(cPrev, cCur) - max(cPrev2, cNext),
                                      min(cPrev2, cNext) - min(cPrev, cCur));
                    if (any(stroke >= int3(48, 20, 20))) narrow++;
                }

                uint sFlat = simd_sum(flat);
                uint sCrisp = simd_sum(crispY);
                uint sSharp = simd_sum(sharpC);
                uint sDCrisp = simd_sum(dCrispY);
                uint sDSharp = simd_sum(dSharpC);
                uint sNarrow = simd_sum(narrow);
                if (lane == 0u) {
                    uint col = tgid.x;  // 1 TG wide = 32 lanes x 4 px = 128 px = 1 exact tile!
                    if (checkS) {
                        if (sFlat)  atomic_fetch_add_explicit(&info[s].flatCount, sFlat, memory_order_relaxed);
                        if (sCrisp) atomic_fetch_add_explicit(&info[s].crispYCount, sCrisp, memory_order_relaxed);
                        if (sSharp) atomic_fetch_add_explicit(&info[s].sharpFlatChroma, sSharp, memory_order_relaxed);
                        bool tileDirty = bit40(plans[s].dirtyLo, plans[s].dirtyHi, col);
                        if (tileDirty) {
                            if (sFlat)   atomic_fetch_add_explicit(&info[s].dirtyFlatCount, sFlat, memory_order_relaxed);
                            if (sDCrisp) atomic_fetch_add_explicit(&info[s].dirtyCrispYCount, sDCrisp, memory_order_relaxed);
                            if (sDSharp) atomic_fetch_add_explicit(&info[s].dirtySharpFlatChroma, sDSharp, memory_order_relaxed);
                        }
                        if (sNarrow >= 5u) {
                            atomic_store_explicit(&info[s].hasNarrowStrokes, 1u, memory_order_relaxed);
                            if (tileDirty) {
                                atomic_store_explicit(&info[s].dirtyHasNarrowStrokes, 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if (checkN && sNarrow >= 5u) {
                        atomic_store_explicit(&info[neighbor].hasNarrowStrokes, 1u, memory_order_relaxed);
                        if (bit40(plans[neighbor].dirtyLo, plans[neighbor].dirtyHi, col)) {
                            atomic_store_explicit(&info[neighbor].dirtyHasNarrowStrokes, 1u, memory_order_relaxed);
                        }
                    }
                }
            }

            // =========================================================================
            // 8. Route Every Strip & Populate ALL Indirect Dispatch Lists + Indirect Args!
            // =========================================================================
            kernel void enc_route_strips(
                device const StripInfoRO *info [[buffer(0)]],
                device const int *reuseSlots [[buffer(1)]],
                device MotionPlan *plans [[buffer(2)]],
                device DispatchLists *lists [[buffer(3)]],
                device IndirectSlot *indArgs [[buffer(4)]],
                device uint *compactSizes [[buffer(5)]],
                constant FrameParams &params [[buffer(6)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid != 0u) return;
                uint resWordOffset = 0u;
                const uint maxResWords = STRIPS * 20u * MOTION_TILE_WORDS;
                uint motionCnt = 0u, refCopyCnt = 0u, rankCnt = 0u, photoCnt = 0u, chromaCnt = 0u, compactCnt = 0u;
                uint maxChromaBlocks = 0u;

                for (uint s = 0u; s < STRIPS; s++) {
                    compactSizes[s] = 0u;
                    bool isChanged = (info[s].changed != 0u);
                    bool isCarry = (!isChanged && params.hasPrev != 0u && bit45(params.lastMaskLo, params.lastMaskHi, s));
                    if (isChanged || isCarry) {
                        lists->refCopyStrips[refCopyCnt++] = s;
                    }
                    if (!isChanged || reuseSlots[s] >= 0) {
                        plans[s].route = 0u;
                        continue;
                    }

                    bool forced = bit45(params.forceLo, params.forceHi, s);
                    bool isTextOrUI = (info[s].flatCount >= 131000u)
                                   || (info[s].flatCount >= 41000u && (info[s].crispYCount > 0u || info[s].sharpFlatChroma > 0u))
                                   || (info[s].crispYCount >= 32u)
                                   || (info[s].sharpFlatChroma >= 24u)
                                   || (info[s].hasNarrowStrokes != 0u);

                    uint dirtyCnt = plans[s].dirtyCount;
                    uint movedAny = plans[s].movedLo | plans[s].movedHi;
                    bool canMotion = (params.hasPrev != 0u) && (params.motionCopies != 0u) && !forced
                                     && (movedAny != 0u || dirtyCnt < TILES);

                    bool want420 = (params.qualityMode == 2u || params.qualityMode == 4u);
                    bool protectsText = (params.qualityMode == 1u || params.qualityMode == 2u);

                    // Small/medium stationary video windows (4..12 dirty tiles = 512..1536 px wide, no scroll motion):
                    // prefer 100%-GPU Tile-Masked Tag 9 over CPU LZ4 whenever dirty tiles have no crisp text/UI!
                    // Scrolling (movedAny != 0), typing/cursor (dirtyCnt < 4), and text/UI still take lossless route 1.
                    if (params.chromaEnabled != 0u && params.chromaTiles != 0u && params.qualityMode != 0u
                        && params.hasPrev != 0u && params.motionCopies != 0u && !forced
                        && movedAny == 0u && dirtyCnt >= 4u && dirtyCnt <= 12u) {
                        bool dirtyIsTextOrUI = (info[s].dirtyFlatCount >= dirtyCnt * 3275u)
                                            || (info[s].dirtyFlatCount >= dirtyCnt * 1025u
                                                && (info[s].dirtyCrispYCount > 0u || info[s].dirtySharpFlatChroma > 0u))
                                            || (info[s].dirtyCrispYCount >= 16u)
                                            || (info[s].dirtySharpFlatChroma >= 12u)
                                            || (info[s].dirtyHasNarrowStrokes != 0u);
                        if (!protectsText || !dirtyIsTextOrUI) {
                            plans[s].route = want420 ? 9u : 8u;
                            lists->chromaStrips[chromaCnt++] = s;
                            lists->compactStrips[compactCnt++] = s;
                            uint nb = want420 ? (dirtyCnt + ((dirtyCnt + 1u) >> 1u)) : (2u * dirtyCnt);
                            if (nb > maxChromaBlocks) maxChromaBlocks = nb;
                            continue;
                        }
                    }

                    uint motionLimit = (params.photoEnabled != 0u || (params.chromaEnabled != 0u && params.qualityMode != 0u)) ? 12u : 20u;
                    if (canMotion && dirtyCnt <= motionLimit) {
                        uint needWords = dirtyCnt * MOTION_TILE_WORDS;
                        if (resWordOffset + needWords <= maxResWords) {
                            plans[s].route = 1u;
                            plans[s].residualOffset = resWordOffset;
                            resWordOffset += needWords;
                            if (dirtyCnt > 0u) lists->motionStrips[motionCnt++] = s;
                            continue;
                        }
                    }

                    uint nonStatClean = ((plans[s].movedLo & ~plans[s].dirtyLo) & info[s].changedTilesLo)
                                      | ((plans[s].movedHi & ~plans[s].dirtyHi) & info[s].changedTilesHi);
                    if (params.chromaEnabled != 0u && params.chromaTiles != 0u && params.qualityMode != 0u
                        && params.hasPrev != 0u && params.motionCopies != 0u && !forced
                        && nonStatClean == 0u && dirtyCnt >= 1u && dirtyCnt <= 35u) {
                        bool dirtyIsTextOrUI = (info[s].dirtyFlatCount >= dirtyCnt * 3275u)
                                            || (info[s].dirtyFlatCount >= dirtyCnt * 1025u
                                                && (info[s].dirtyCrispYCount > 0u || info[s].dirtySharpFlatChroma > 0u))
                                            || (info[s].dirtyCrispYCount >= 16u)
                                            || (info[s].dirtySharpFlatChroma >= 12u)
                                            || (info[s].dirtyHasNarrowStrokes != 0u);
                        if (!protectsText || !dirtyIsTextOrUI) {
                            plans[s].route = want420 ? 9u : 8u;
                            lists->chromaStrips[chromaCnt++] = s;
                            lists->compactStrips[compactCnt++] = s;
                            uint nb = want420 ? (dirtyCnt + ((dirtyCnt + 1u) >> 1u)) : (2u * dirtyCnt);
                            if (nb > maxChromaBlocks) maxChromaBlocks = nb;
                            continue;
                        }
                    }

                    bool wantChroma = (params.chromaEnabled != 0u && params.qualityMode != 0u)
                                      && (!protectsText || !isTextOrUI);

                    if (wantChroma) {
                        plans[s].route = want420 ? 6u : 5u;
                        lists->chromaStrips[chromaCnt++] = s;
                        lists->compactStrips[compactCnt++] = s;
                        uint nb = want420 ? 60u : 80u;
                        if (nb > maxChromaBlocks) maxChromaBlocks = nb;
                    } else if (params.photoEnabled != 0u) {
                        if (params.depth8 != 0u) {
                            plans[s].route = 2u;
                        } else if (params.photoRank != 0u) {
                            plans[s].route = 4u;
                            lists->rankStrips[rankCnt++] = s;
                        } else {
                            plans[s].route = 3u;
                        }
                        lists->photoStrips[photoCnt++] = s;
                        lists->compactStrips[compactCnt++] = s;
                    } else {
                        plans[s].route = 7u;
                    }
                }

                // Populate indirect dispatch args: 0 TGs skips the entire pass on GPU!
                indArgs[0] = { motionCnt > 0u ? 40u : 0u, motionCnt, motionCnt > 0u ? 1u : 0u, 0u };
                indArgs[1] = { refCopyCnt > 0u ? 40u : 0u, refCopyCnt * 16u, refCopyCnt > 0u ? 1u : 0u, 0u };
                indArgs[2] = { rankCnt, rankCnt > 0u ? 1u : 0u, rankCnt > 0u ? 1u : 0u, 0u };
                indArgs[3] = { photoCnt > 0u ? MAX_BLOCKS : 0u, photoCnt, photoCnt > 0u ? 1u : 0u, 0u };
                bool is420Mode = (params.qualityMode == 2u || params.qualityMode == 4u);
                if (is420Mode) {
                    indArgs[4] = { chromaCnt > 0u ? 40u : 0u, chromaCnt * 8u, chromaCnt > 0u ? 1u : 0u, 0u };
                } else {
                    indArgs[4] = { chromaCnt > 0u ? 80u : 0u, chromaCnt * 16u, chromaCnt > 0u ? 1u : 0u, 0u };
                }
                indArgs[5] = { maxChromaBlocks, chromaCnt, chromaCnt > 0u ? 1u : 0u, 0u };
                indArgs[6] = { compactCnt, compactCnt > 0u ? 1u : 0u, compactCnt > 0u ? 1u : 0u, 0u };
                indArgs[7] = { 0u, 0u, 0u, 0u };
            }

            // =========================================================================
            // 9. Indirect Motion Dirty-Tile Residual Pack (40 x motionCnt TGs)
            // =========================================================================
            kernel void enc_motion_pack(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const uint *prev [[buffer(0)]],
                device const MotionPlan *plans [[buffer(1)]],
                device const DispatchLists *lists [[buffer(2)]],
                device uint *dirtyResiduals [[buffer(3)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint2 tid2 [[thread_position_in_threadgroup]]
            ) {
                uint col = tgid.x;
                uint s = lists->motionStrips[tgid.y];
                MotionPlan p = plans[s];
                uint bit = 1u << (col & 31u);
                bool isDirty = ((col < 32u ? p.dirtyLo : p.dirtyHi) & bit) != 0u;
                if (!isDirty) return;

                uint before = (col < 32u) ? popcount(p.dirtyLo & (bit - 1u))
                                          : popcount(p.dirtyLo) + popcount(p.dirtyHi & (bit - 1u));
                bool isMoved = ((col < 32u ? p.movedLo : p.movedHi) & bit) != 0u;
                int ox = isMoved ? p.dx : 0;
                int oy = isMoved ? p.dy : 0;
                uint top = s * ROWS;
                uint xBase = col * 128u;
                uint outTileBase = p.residualOffset + before * MOTION_TILE_WORDS;

                uint lx = tid2.x * 4u;
                uint x = xBase + lx;
                uint sx = uint(int(x) + ox);
                for (uint r = tid2.y; r < ROWS; r += 4u) {
                    uint y = top + r;
                    uint sy = uint(int(y) + oy);
                    uint prevIdx = sy * W + sx;
                    uint outIdx = outTileBase + r * 128u + lx;
                    dirtyResiduals[outIdx + 0u] = cur.read(uint2(x + 0u, y)).r - prev[prevIdx + 0u];
                    dirtyResiduals[outIdx + 1u] = cur.read(uint2(x + 1u, y)).r - prev[prevIdx + 1u];
                    dirtyResiduals[outIdx + 2u] = cur.read(uint2(x + 2u, y)).r - prev[prevIdx + 2u];
                    dirtyResiduals[outIdx + 3u] = cur.read(uint2(x + 3u, y)).r - prev[prevIdx + 3u];
                }
            }

            // =========================================================================
            // 10. Indirect Reference Update (only touched strips: 40 x refCopyCnt*16 TGs!)
            // =========================================================================
            kernel void enc_ref_copy(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const uint *prevScalar [[buffer(0)]],
                device uint4 *next [[buffer(1)]],
                device uint4 *rawPrev [[buffer(2)]],
                device const uint4 *cacheStorage [[buffer(3)]],
                device const StripInfoRO *info [[buffer(4)]],
                device const int *reuseSlots [[buffer(5)]],
                device const MotionPlan *plans [[buffer(6)]],
                device const DispatchLists *lists [[buffer(7)]],
                constant FrameParams &params [[buffer(8)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint2 tid2 [[thread_position_in_threadgroup]]
            ) {
                uint s = lists->refCopyStrips[tgid.y >> 4u];
                uint localRow = (tgid.y & 15u) * 4u + tid2.y;
                uint y = s * ROWS + localRow;
                uint gx = tgid.x * 32u + tid2.x;
                uint x = gx * 4u;
                uint idx4 = y * 1280u + gx;
                device const uint4 *prev4 = reinterpret_cast<device const uint4 *>(prevScalar);

                if (info[s].changed != 0u) {
                    int slot = reuseSlots[s];
                    if (slot >= 0) {
                        uint4 rc = cacheStorage[uint(slot) * STRIP_UINT4S + localRow * 1280u + gx];
                        next[idx4] = rc;
                        if (params.writeRawPrev != 0u) rawPrev[idx4] = rc;
                        return;
                    }
                    uint route = plans[s].route;
                    uint4 c4 = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                     cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                    if (route == 1u) {
                        uint col = tgid.x;
                        bool isDirty = bit40(plans[s].dirtyLo, plans[s].dirtyHi, col);
                        bool isMoved = bit40(plans[s].movedLo, plans[s].movedHi, col);
                        if (isDirty) {
                            next[idx4] = c4;
                        } else if (isMoved) {
                            uint sy = uint(int(y) + plans[s].dy);
                            uint sx = uint(int(x) + plans[s].dx);
                            uint pBase = sy * W + sx;
                            next[idx4] = uint4(prevScalar[pBase], prevScalar[pBase + 1u],
                                               prevScalar[pBase + 2u], prevScalar[pBase + 3u]);
                        } else {
                            next[idx4] = prev4[idx4];
                        }
                    } else if (route == 8u || route == 9u) {
                        if (!bit40(plans[s].dirtyLo, plans[s].dirtyHi, tgid.x)) next[idx4] = prev4[idx4];
                    } else if (route != 5u && route != 6u) {
                        next[idx4] = c4;
                    }
                    if (params.writeRawPrev != 0u) {
                        rawPrev[idx4] = c4;
                    }
                } else {
                    next[idx4] = prev4[idx4];
                }
            }

            // =========================================================================
            // 11. Indirect GPU Rank Table Builder (check-before-atomic, 4 px/iter)
            // =========================================================================
            kernel void enc_photo_rank_hist(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const DispatchLists *lists [[buffer(0)]],
                device uint *rankHist [[buffer(1)]],
                device uchar *rankMap [[buffer(2)]],
                device uint *rankOk [[buffer(3)]],
                uint tgid [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint s = lists->rankStrips[tgid];

                threadgroup atomic_uint seen[3][32];
                if (tid < 96u) {
                    atomic_store_explicit(&seen[tid >> 5u][tid & 31u], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint top = s * ROWS;
                bool hasLast = false;
                uint lastPx = 0u;
                for (uint row = 0u; row < ROWS; row++) {
                    uint y = top + row;
                    for (uint x = tid * 4u; x < W; x += 1024u) {
                        uint4 px = uint4(cur.read(uint2(x + 0u, y)).r, cur.read(uint2(x + 1u, y)).r,
                                         cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                        uint arr[4] = { px.x, px.y, px.z, px.w };
                        for (uint k = 0u; k < 4u; k++) {
                            uint w = arr[k];
                            if (hasLast && w == lastPx) continue;
                            hasLast = true;
                            lastPx = w;
                            uint c0 = w & 1023u;
                            uint c1 = (w >> 10u) & 1023u;
                            uint c2 = (w >> 20u) & 1023u;
                            uint b0 = 1u << (c0 & 31u);
                            uint b1 = 1u << (c1 & 31u);
                            uint b2 = 1u << (c2 & 31u);
                            if ((atomic_load_explicit(&seen[0][c0 >> 5u], memory_order_relaxed) & b0) == 0u)
                                atomic_fetch_or_explicit(&seen[0][c0 >> 5u], b0, memory_order_relaxed);
                            if ((atomic_load_explicit(&seen[1][c1 >> 5u], memory_order_relaxed) & b1) == 0u)
                                atomic_fetch_or_explicit(&seen[1][c1 >> 5u], b1, memory_order_relaxed);
                            if ((atomic_load_explicit(&seen[2][c2 >> 5u], memory_order_relaxed) & b2) == 0u)
                                atomic_fetch_or_explicit(&seen[2][c2 >> 5u], b2, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup uint chTotal[3];
                if (sgId < 3u) {
                    uint ch = sgId;
                    uint word = atomic_load_explicit(&seen[ch][lane], memory_order_relaxed);
                    rankHist[s * 96u + ch * 32u + lane] = word;
                    uint cnt = popcount(word);
                    uint prefix = simd_prefix_exclusive_sum(cnt);
                    uint total = simd_sum(cnt);
                    if (lane == 0u) chTotal[ch] = total;
                    if (total <= 256u) {
                        uint r = prefix;
                        device uchar *dst = rankMap + s * 3072u + ch * 1024u + lane * 32u;
                        uint m = word;
                        while (m != 0u) {
                            uint b = ctz(m);
                            dst[b] = uchar(r++);
                            m &= m - 1u;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    rankOk[s] = (chTotal[0] <= 256u && chTotal[1] <= 256u && chTotal[2] <= 256u) ? 1u : 0u;
                }
            }

            // =========================================================================
            // 12. Indirect GPU Tag 8 RetinaPhoto Encoder with threadgroup sRankMap
            // =========================================================================
            static inline uint to_rank_word_tg(uint w, threadgroup const uchar *rmap) {
                uint c0 = uint(rmap[w & 1023u]);
                uint c1 = uint(rmap[1024u + ((w >> 10u) & 1023u)]);
                uint c2 = uint(rmap[2048u + ((w >> 20u) & 1023u)]);
                return c0 | (c1 << 8u) | (c2 << 16u) | ((w >> 30u) << 24u);
            }

            kernel void enc_photo_encode_blocks(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const MotionPlan *plans [[buffer(0)]],
                device const DispatchLists *lists [[buffer(1)]],
                device const uchar *rankMap [[buffer(2)]],
                device const uint *rankOk [[buffer(3)]],
                device uchar *blockOut [[buffer(4)]],
                device uint *blockSizes [[buffer(5)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint b = tgid.x;
                uint s = lists->photoStrips[tgid.y];
                uint route = plans[s].route;

                bool ranked = (route == 4u) && (rankOk[s] != 0u);
                bool is8 = (route == 2u);
                uint top = s * ROWS;
                uint blockStart = b * BLOCK_WORDS;

                threadgroup uint planes[32][64];
                threadgroup uint planeSizes[32];
                threadgroup uint planeGMasks[32];
                threadgroup uint planeRaw[32];
                threadgroup uint planeOffsets[32];
                threadgroup uchar sRankMap[3072];

                if (ranked) {
                    device const uint *rm32 = reinterpret_cast<device const uint *>(rankMap + s * 3072u);
                    threadgroup uint *dst32 = reinterpret_cast<threadgroup uint *>(sRankMap);
                    for (uint i = tid; i < 768u; i += 256u) dst32[i] = rm32[i];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                for (uint iter = 0u; iter < 8u; iter++) {
                    uint g = iter * 8u + sgId;
                    uint k = blockStart + g * 32u + lane;
                    uint row = k / W;
                    uint x = k % W;
                    uint y = top + row;
                    uint c = cur.read(uint2(x, y)).r;
                    uint leftC = simd_shuffle_up(c, 1u);
                    uint p = (row == 0u)
                        ? ((x == 0u) ? 0u : ((lane > 0u) ? leftC : cur.read(uint2(x - 1u, y)).r))
                        : cur.read(uint2(x, y - 1u)).r;
                    uint r;
                    if (ranked) {
                        uint rc = to_rank_word_tg(c, sRankMap);
                        uint rp = (row == 0u && x == 0u) ? 0u : to_rank_word_tg(p, sRankMap);
                        r = zig8(fold8(sub8(rc, rp), 0x00FF00FFu));
                    } else if (is8) {
                        r = zig8(fold8(sub8(c, p), 0x00FF00FFu));
                    } else {
                        r = split10(sub10(c, p), 0x0FF000FFu);
                    }
                    uint orAll = simd_or(r);
                    planes[lane][g] = 0u;
                    uint m = orAll;
                    while (m != 0u) {
                        uint bit = ctz(m);
                        m &= m - 1u;
                        uint wPlane = uint(static_cast<simd_vote::vote_t>(simd_ballot((r & (1u << bit)) != 0u)));
                        if (lane == 0u) planes[bit][g] = wPlane;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint bIdx = s * MAX_BLOCKS + b;
                code_planes_tg(planes, planeSizes, planeGMasks, planeRaw, planeOffsets,
                               blockOut + bIdx * BLOCK_STRIDE, blockSizes + bIdx, sgId, lane);
            }

            // =========================================================================
            // 13A. Indirect Single-Read YCoCg 4:2:2 Prep (80 x chromaCnt*16 TGs)
            // =========================================================================
            kernel void enc_ycocg422_prep(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const MotionPlan *plans [[buffer(0)]],
                device const DispatchLists *lists [[buffer(1)]],
                device uint *ycocgOut [[buffer(2)]],
                device uint2 *refsNext2 [[buffer(3)]],
                constant FrameParams &params [[buffer(4)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint2 tid2 [[thread_position_in_threadgroup]]
            ) {
                uint s = lists->chromaStrips[tgid.y >> 4u];
                uint localRow = (tgid.y & 15u) * 4u + tid2.y;
                uint y = s * ROWS + localRow;
                uint xPair = tgid.x * 32u + tid2.x;
                if (plans[s].route == 8u && !bit40(plans[s].dirtyLo, plans[s].dirtyHi, xPair >> 6u)) return;

                bool d8 = params.depth8 != 0u;
                int r0, g0, b0, r1, g1, b1;
                extract_rgb8(cur.read(uint2(2u * xPair, y)).r, d8, r0, g0, b0);
                extract_rgb8(cur.read(uint2(2u * xPair + 1u, y)).r, d8, r1, g1, b1);
                uint y0 = uint((r0 + 2 * g0 + b0 + 2) >> 2);
                uint y1 = uint((r1 + 2 * g1 + b1 + 2) >> 2);
                int rA = (r0 + r1 + 1) >> 1;
                int gA = (g0 + g1 + 1) >> 1;
                int bA = (b0 + b1 + 1) >> 1;
                uint co = uint((rA - bA + 256) >> 1);
                uint cg = uint((2 * gA - rA - bA + 512) >> 2);

                uint idx = y * 2560u + xPair;
                ycocgOut[idx] = y0 | (y1 << 8u) | (co << 16u) | (cg << 24u);
                refsNext2[idx] = uint2(ycocg_to_px(y0, co, cg, d8), ycocg_to_px(y1, co, cg, d8));
            }

            // =========================================================================
            // 13B. Indirect Tag 9 YCoCg 4:2:2 Block Coder (maxChromaBlocks x chromaCnt TGs)
            // =========================================================================
            kernel void enc_chroma422_blocks(
                device const uint *ycocg [[buffer(0)]],
                device const MotionPlan *plans [[buffer(1)]],
                device const DispatchLists *lists [[buffer(2)]],
                device uchar *blockOut [[buffer(3)]],
                device uint *blockSizes [[buffer(4)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint b = tgid.x;
                uint s = lists->chromaStrips[tgid.y];
                MotionPlan p = plans[s];
                bool masked = (p.route == 8u);
                uint col = 0u, halfIdx = 0u;
                if (masked) {
                    uint t = b >> 1u;
                    if (t >= p.dirtyCount) return;
                    col = nth_set_bit(p.dirtyLo, p.dirtyHi, t);
                    halfIdx = b & 1u;
                }

                uint top = s * ROWS;
                uint blockStart = b * BLOCK_WORDS;

                threadgroup uint planes[32][64];
                threadgroup uint planeSizes[32];
                threadgroup uint planeGMasks[32];
                threadgroup uint planeRaw[32];
                threadgroup uint planeOffsets[32];

                for (uint iter = 0u; iter < 8u; iter++) {
                    uint g = iter * 8u + sgId;
                    uint cw, pw;
                    if (!masked) {
                        uint k = blockStart + g * 32u + lane;
                        uint row = k / 2560u;
                        uint xPair = k % 2560u;
                        uint y = top + row;
                        cw = ycocg[y * 2560u + xPair];
                        uint leftW = simd_shuffle_up(cw, 1u);
                        pw = (row == 0u)
                            ? ((xPair == 0u) ? 0u : ((lane > 0u) ? leftW : ycocg[y * 2560u + xPair - 1u]))
                            : ycocg[(y - 1u) * 2560u + xPair];
                    } else {
                        uint k = halfIdx * BLOCK_WORDS + g * 32u + lane;
                        uint row = k >> 6u;
                        uint lx = k & 63u;
                        uint xPair = col * 64u + lx;
                        uint y = top + row;
                        cw = ycocg[y * 2560u + xPair];
                        uint leftW = simd_shuffle_up(cw, 1u);
                        pw = (row == 0u)
                            ? ((lx == 0u) ? 0u : ((lane > 0u) ? leftW : ycocg[y * 2560u + xPair - 1u]))
                            : ycocg[(y - 1u) * 2560u + xPair];
                    }
                    uint r = zig8(sub8(cw, pw));
                    uint orAll = simd_or(r);
                    planes[lane][g] = 0u;
                    uint m = orAll;
                    while (m != 0u) {
                        uint bit = ctz(m);
                        m &= m - 1u;
                        uint wPlane = uint(static_cast<simd_vote::vote_t>(simd_ballot((r & (1u << bit)) != 0u)));
                        if (lane == 0u) planes[bit][g] = wPlane;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint bIdx = s * MAX_BLOCKS + b;
                code_planes_tg(planes, planeSizes, planeGMasks, planeRaw, planeOffsets,
                               blockOut + bIdx * BLOCK_STRIDE, blockSizes + bIdx, sgId, lane);
            }

            // =========================================================================
            // 14A. Indirect Single-Read YCoCg 4:2:0 Prep (40 x chromaCnt*8 TGs)
            // =========================================================================
            kernel void enc_ycocg420_prep(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const MotionPlan *plans [[buffer(0)]],
                device const DispatchLists *lists [[buffer(1)]],
                device uint *ycocgOut [[buffer(2)]],
                device uint4 *refsNext4 [[buffer(3)]],
                constant FrameParams &params [[buffer(4)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint2 tid2 [[thread_position_in_threadgroup]]
            ) {
                uint s = lists->chromaStrips[tgid.y >> 3u];
                uint localCy = (tgid.y & 7u) * 4u + tid2.y;
                uint cy = s * 32u + localCy;
                uint yTop = cy * 2u;
                uint xWord = tgid.x * 32u + tid2.x;
                if (plans[s].route == 9u && !bit40(plans[s].dirtyLo, plans[s].dirtyHi, tgid.x)) return;

                bool d8 = params.depth8 != 0u;
                uint x0 = xWord * 4u;
                int r00, g00, b00, r01, g01, b01, r02, g02, b02, r03, g03, b03;
                int r10, g10, b10, r11, g11, b11, r12, g12, b12, r13, g13, b13;
                extract_rgb8(cur.read(uint2(x0 + 0u, yTop)).r,      d8, r00, g00, b00);
                extract_rgb8(cur.read(uint2(x0 + 1u, yTop)).r,      d8, r01, g01, b01);
                extract_rgb8(cur.read(uint2(x0 + 2u, yTop)).r,      d8, r02, g02, b02);
                extract_rgb8(cur.read(uint2(x0 + 3u, yTop)).r,      d8, r03, g03, b03);
                extract_rgb8(cur.read(uint2(x0 + 0u, yTop + 1u)).r, d8, r10, g10, b10);
                extract_rgb8(cur.read(uint2(x0 + 1u, yTop + 1u)).r, d8, r11, g11, b11);
                extract_rgb8(cur.read(uint2(x0 + 2u, yTop + 1u)).r, d8, r12, g12, b12);
                extract_rgb8(cur.read(uint2(x0 + 3u, yTop + 1u)).r, d8, r13, g13, b13);

                uint y00 = uint((r00 + 2 * g00 + b00 + 2) >> 2);
                uint y01 = uint((r01 + 2 * g01 + b01 + 2) >> 2);
                uint y02 = uint((r02 + 2 * g02 + b02 + 2) >> 2);
                uint y03 = uint((r03 + 2 * g03 + b03 + 2) >> 2);
                uint y10 = uint((r10 + 2 * g10 + b10 + 2) >> 2);
                uint y11 = uint((r11 + 2 * g11 + b11 + 2) >> 2);
                uint y12 = uint((r12 + 2 * g12 + b12 + 2) >> 2);
                uint y13 = uint((r13 + 2 * g13 + b13 + 2) >> 2);

                int rA0 = (r00 + r01 + r10 + r11 + 2) >> 2;
                int gA0 = (g00 + g01 + g10 + g11 + 2) >> 2;
                int bA0 = (b00 + b01 + b10 + b11 + 2) >> 2;
                uint co0 = uint((rA0 - bA0 + 256) >> 1);
                uint cg0 = uint((2 * gA0 - rA0 - bA0 + 512) >> 2);

                int rA1 = (r02 + r03 + r12 + r13 + 2) >> 2;
                int gA1 = (g02 + g03 + g12 + g13 + 2) >> 2;
                int bA1 = (b02 + b03 + b12 + b13 + 2) >> 2;
                uint co1 = uint((rA1 - bA1 + 256) >> 1);
                uint cg1 = uint((2 * gA1 - rA1 - bA1 + 512) >> 2);

                threadgroup uint tgCo0[4][32], tgCo1[4][32], tgCg0[4][32], tgCg1[4][32];
                if (params.mergeChroma != 0u) {
                    tgCo0[tid2.y][tid2.x] = co0;
                    tgCo1[tid2.y][tid2.x] = co1;
                    tgCg0[tid2.y][tid2.x] = cg0;
                    tgCg1[tid2.y][tid2.x] = cg1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint py = tid2.y ^ 1u;
                    uint pCo0 = tgCo0[py][tid2.x], pCo1 = tgCo1[py][tid2.x];
                    uint pCg0 = tgCg0[py][tid2.x], pCg1 = tgCg1[py][tid2.x];
                    uint mnCo = min(min(co0, co1), min(pCo0, pCo1));
                    uint mxCo = max(max(co0, co1), max(pCo0, pCo1));
                    if (mxCo - mnCo <= 2u) {
                        uint mid = (co0 + co1 + pCo0 + pCo1 + 2u) >> 2u;
                        co0 = mid; co1 = mid;
                    } else {
                        merge_similar_chroma(co0, co1);
                    }
                    uint mnCg = min(min(cg0, cg1), min(pCg0, pCg1));
                    uint mxCg = max(max(cg0, cg1), max(pCg0, pCg1));
                    if (mxCg - mnCg <= 2u) {
                        uint mid = (cg0 + cg1 + pCg0 + pCg1 + 2u) >> 2u;
                        cg0 = mid; cg1 = mid;
                    } else {
                        merge_similar_chroma(cg0, cg1);
                    }
                }

                ycocgOut[yTop * 1280u + xWord] = y00 | (y01 << 8u) | (y02 << 16u) | (y03 << 24u);
                ycocgOut[(yTop + 1u) * 1280u + xWord] = y10 | (y11 << 8u) | (y12 << 16u) | (y13 << 24u);
                ycocgOut[LUMA420_TOTAL + cy * 1280u + xWord] = co0 | (cg0 << 8u) | (co1 << 16u) | (cg1 << 24u);

                refsNext4[yTop * 1280u + xWord] = uint4(
                    ycocg_to_px(y00, co0, cg0, d8), ycocg_to_px(y01, co0, cg0, d8),
                    ycocg_to_px(y02, co1, cg1, d8), ycocg_to_px(y03, co1, cg1, d8));
                refsNext4[(yTop + 1u) * 1280u + xWord] = uint4(
                    ycocg_to_px(y10, co0, cg0, d8), ycocg_to_px(y11, co0, cg0, d8),
                    ycocg_to_px(y12, co1, cg1, d8), ycocg_to_px(y13, co1, cg1, d8));
            }

            // =========================================================================
            // 14B. Indirect Tag 9 YCoCg 4:2:0 Block Coder (maxChromaBlocks x chromaCnt TGs)
            // =========================================================================
            kernel void enc_chroma420_blocks(
                device const uint *ycocg [[buffer(0)]],
                device const MotionPlan *plans [[buffer(1)]],
                device const DispatchLists *lists [[buffer(2)]],
                device uchar *blockOut [[buffer(3)]],
                device uint *blockSizes [[buffer(4)]],
                constant FrameParams &params [[buffer(5)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint b = tgid.x;
                uint s = lists->chromaStrips[tgid.y];
                MotionPlan p = plans[s];
                bool masked = (p.route == 9u);
                uint K = p.dirtyCount;
                bool isChroma;
                uint col0 = 0u, col1 = 0u;
                bool hasCol1 = false;

                if (!masked) {
                    isChroma = b >= 40u;
                } else {
                    uint totalBlocks = K + ((K + 1u) >> 1u);
                    if (b >= totalBlocks) return;
                    isChroma = b >= K;
                    if (!isChroma) {
                        col0 = nth_set_bit(p.dirtyLo, p.dirtyHi, b);
                    } else {
                        uint pairIdx = b - K;
                        col0 = nth_set_bit(p.dirtyLo, p.dirtyHi, 2u * pairIdx);
                        if (2u * pairIdx + 1u < K) {
                            col1 = nth_set_bit(p.dirtyLo, p.dirtyHi, 2u * pairIdx + 1u);
                            hasCol1 = true;
                        }
                    }
                }

                uint top = s * ROWS;
                uint topC = s * 32u;
                uint blockStart = (isChroma ? (b - 40u) : b) * BLOCK_WORDS;

                threadgroup uint planes[32][64];
                threadgroup uint planeSizes[32];
                threadgroup uint planeGMasks[32];
                threadgroup uint planeRaw[32];
                threadgroup uint planeOffsets[32];

                for (uint iter = 0u; iter < 8u; iter++) {
                    uint g = iter * 8u + sgId;
                    uint r;
                    if (!masked) {
                        uint k = blockStart + g * 32u + lane;
                        uint row = k / 1280u;
                        uint xWord = k % 1280u;
                        uint base = isChroma ? (LUMA420_TOTAL + (topC + row) * 1280u) : ((top + row) * 1280u);
                        uint cw = ycocg[base + xWord];
                        uint leftW = simd_shuffle_up(cw, 1u);
                        uint pw = (row == 0u)
                            ? ((xWord == 0u) ? 0u : ((lane > 0u) ? leftW : ycocg[base + xWord - 1u]))
                            : ycocg[base - 1280u + xWord];
                        r = sub8(cw, pw);
                    } else if (!isChroma) {
                        uint k = g * 32u + lane;
                        uint row = k >> 5u;
                        uint lx = k & 31u;
                        uint xWord = col0 * 32u + lx;
                        uint base = (top + row) * 1280u;
                        uint cw = ycocg[base + xWord];
                        uint leftW = simd_shuffle_up(cw, 1u);
                        uint pw = (row == 0u) ? ((lx == 0u) ? 0u : leftW) : ycocg[base - 1280u + xWord];
                        r = sub8(cw, pw);
                    } else {
                        uint k = g * 32u + lane;
                        bool second = k >= 1024u;
                        if (second && !hasCol1) {
                            r = 0u;
                        } else {
                            uint lk = k & 1023u;
                            uint row = lk >> 5u;
                            uint lx = lk & 31u;
                            uint col = second ? col1 : col0;
                            uint xWord = col * 32u + lx;
                            uint base = LUMA420_TOTAL + (topC + row) * 1280u;
                            uint cw = ycocg[base + xWord];
                            uint leftW = simd_shuffle_up(cw, 1u);
                            uint pw = (row == 0u) ? ((lx == 0u) ? 0u : leftW) : ycocg[base - 1280u + xWord];
                            r = sub8(cw, pw);
                        }
                    }
                    if (params.predict420 != 0u) r = sub8(r, r << (isChroma ? 16u : 8u));
                    r = zig8(r);
                    uint orAll = simd_or(r);
                    planes[lane][g] = 0u;
                    uint m = orAll;
                    while (m != 0u) {
                        uint bit = ctz(m);
                        m &= m - 1u;
                        uint wPlane = uint(static_cast<simd_vote::vote_t>(simd_ballot((r & (1u << bit)) != 0u)));
                        if (lane == 0u) planes[bit][g] = wPlane;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint bIdx = s * MAX_BLOCKS + b;
                code_planes_tg(planes, planeSizes, planeGMasks, planeRaw, planeOffsets,
                               blockOut + bIdx * BLOCK_STRIDE, blockSizes + bIdx, sgId, lane);
            }

            // =========================================================================
            // 15. Indirect Compact GPU-encoded Strips (compactCnt TGs, packed_uchar4)
            // =========================================================================
            kernel void enc_compact_strips(
                device const MotionPlan *plans [[buffer(0)]],
                device const DispatchLists *lists [[buffer(1)]],
                device const uint *rankHist [[buffer(2)]],
                device const uint *rankOk [[buffer(3)]],
                device const uchar *blockOut [[buffer(4)]],
                device const uint *blockSizes [[buffer(5)]],
                device uchar *compactOut [[buffer(6)]],
                device uint *compactSizes [[buffer(7)]],
                constant FrameParams &params [[buffer(8)]],
                uint tgid [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint s = lists->compactStrips[tgid];
                MotionPlan p = plans[s];
                uint route = p.route;

                threadgroup uint bOff[160];
                threadgroup uint bLen[160];
                threadgroup uint totalSize;
                threadgroup uint numBlocks;

                if (tid == 0u) {
                    device uchar *dst = compactOut + s * STRIP_BYTES;
                    if (route == 8u || route == 9u) {
                        uint K = p.dirtyCount;
                        uint nb = (route == 8u) ? (2u * K) : (K + ((K + 1u) >> 1u));
                        numBlocks = nb;
                        uint mode = 8u | ((route == 9u) ? 1u : 0u)
                                  | ((params.depth8 != 0u) ? 2u : 0u)
                                  | ((route == 9u && params.predict420 != 0u) ? 4u : 0u);
                        uint at = 12u + 4u * nb;
                        bool overflow = false;
                        for (uint bi = 0u; bi < nb; bi++) {
                            uint sz = blockSizes[s * MAX_BLOCKS + bi];
                            if (sz == 0u || sz >= 8192u) { overflow = true; break; }
                            bOff[bi] = at;
                            bLen[bi] = sz;
                            dst[12u + 4u * bi + 0u] = uchar(sz & 0xFFu);
                            dst[12u + 4u * bi + 1u] = uchar((sz >> 8u) & 0xFFu);
                            dst[12u + 4u * bi + 2u] = uchar((sz >> 16u) & 0xFFu);
                            dst[12u + 4u * bi + 3u] = uchar((sz >> 24u) & 0xFFu);
                            at += sz;
                            if (at >= STRIP_BYTES - 4u) { overflow = true; break; }
                        }
                        if (overflow) {
                            totalSize = 0u;
                            compactSizes[s] = 0u;
                        } else {
                            dst[0] = 9u;
                            dst[1] = uchar(mode);
                            dst[2] = uchar(K);
                            dst[3] = uchar(nb);
                            dst[4] = uchar(p.dirtyLo & 0xFFu);
                            dst[5] = uchar((p.dirtyLo >> 8u) & 0xFFu);
                            dst[6] = uchar((p.dirtyLo >> 16u) & 0xFFu);
                            dst[7] = uchar((p.dirtyLo >> 24u) & 0xFFu);
                            dst[8] = uchar(p.dirtyHi & 0xFFu);
                            dst[9] = 0u; dst[10] = 0u; dst[11] = 0u;
                            totalSize = at;
                            compactSizes[s] = at;
                        }
                    } else {
                        uint tag = (route >= 5u) ? 9u : 8u;
                        uint pieceRows, pieceCount, mode;
                        bool hasTable = false;
                        if (route == 5u) {
                            mode = (params.depth8 != 0u) ? 2u : 0u;
                            pieceRows = 4u; pieceCount = 16u;
                        } else if (route == 6u) {
                            mode = 1u | ((params.depth8 != 0u) ? 2u : 0u) | ((params.predict420 != 0u) ? 4u : 0u);
                            pieceRows = 8u; pieceCount = 12u;
                        } else if (route == 2u) {
                            mode = 1u | 48u;
                            pieceRows = 2u; pieceCount = 32u;
                        } else if (route == 4u && rankOk[s] != 0u) {
                            mode = 3u | 48u;
                            pieceRows = 2u; pieceCount = 32u;
                            hasTable = true;
                        } else {
                            mode = 2u | 48u;
                            pieceRows = 2u; pieceCount = 32u;
                        }

                        uint blocks = pieceCount * 5u;
                        numBlocks = blocks;
                        uint hdr = 4u + 4u * pieceCount;
                        uint at = hdr + (hasTable ? 384u : 0u);
                        bool overflow = false;

                        for (uint c = 0u; c < pieceCount; c++) {
                            uint pSize = 0u;
                            for (uint j = 0u; j < 5u; j++) {
                                uint bi = c * 5u + j;
                                uint sz = blockSizes[s * MAX_BLOCKS + bi];
                                bOff[bi] = at + pSize;
                                bLen[bi] = sz;
                                pSize += sz;
                            }
                            if (pSize == 0u || pSize >= PIECE_BYTES) { overflow = true; break; }
                            dst[4u + 4u * c + 0u] = uchar(pSize & 0xFFu);
                            dst[4u + 4u * c + 1u] = uchar((pSize >> 8u) & 0xFFu);
                            dst[4u + 4u * c + 2u] = uchar((pSize >> 16u) & 0xFFu);
                            dst[4u + 4u * c + 3u] = uchar((pSize >> 24u) & 0xFFu);
                            at += pSize;
                            if (at >= STRIP_BYTES - 4u) { overflow = true; break; }
                        }

                        if (overflow) {
                            totalSize = 0u;
                            compactSizes[s] = 0u;
                        } else {
                            dst[0] = uchar(tag);
                            dst[1] = uchar(mode);
                            dst[2] = uchar(pieceRows);
                            dst[3] = uchar(pieceCount);
                            totalSize = at;
                            compactSizes[s] = at;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint tot = totalSize;
                if (tot == 0u) return;

                device uchar *dst = compactOut + s * STRIP_BYTES;
                if (route == 4u && rankOk[s] != 0u && tid < 96u) {
                    uint w = rankHist[s * 96u + tid];
                    uint off = 132u + tid * 4u;
                    *reinterpret_cast<device packed_uchar4 *>(dst + off) = packed_uchar4(
                        uchar(w & 0xFFu), uchar((w >> 8u) & 0xFFu),
                        uchar((w >> 16u) & 0xFFu), uchar((w >> 24u) & 0xFFu));
                }

                uint nb = numBlocks;
                for (uint bi = sgId; bi < nb; bi += 8u) {
                    uint len = bLen[bi];
                    device const uchar *src = blockOut + (s * MAX_BLOCKS + bi) * BLOCK_STRIDE;
                    device uchar *d = dst + bOff[bi];
                    uint n4 = len >> 2u;
                    for (uint i = lane; i < n4; i += 32u) {
                        *reinterpret_cast<device packed_uchar4 *>(d + i * 4u) =
                            *reinterpret_cast<device const packed_uchar4 *>(src + i * 4u);
                    }
                    uint tail = n4 << 2u;
                    if (tail + lane < len) d[tail + lane] = src[tail + lane];
                }
            }

            // =========================================================================
            // 16A. Plan Direct DR20 Wire Packing & Write Indirect Args (0 TGs when skipped!)
            // =========================================================================
            kernel void enc_pack_wire_plan(
                device const StripInfoRO *info [[buffer(0)]],
                device const int *reuseSlots [[buffer(1)]],
                device const MotionPlan *plans [[buffer(2)]],
                device const uint *compactSizes [[buffer(3)]],
                device uchar *wireOut [[buffer(4)]],
                device WirePackPlan *outPlan [[buffer(5)]],
                device IndirectSlot *indArgs [[buffer(6)]],
                constant FrameParams &params [[buffer(7)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid != 0u) return;
                uint maskLo = 0u, maskHi = 0u;
                uint changedCnt = 0u;
                bool canPack = params.wireSlabCap >= 65536u;
                uint cursor = 20u;

                for (uint s = 0u; s < STRIPS; s++) {
                    outPlan->stripOffset[s] = 0u;
                    outPlan->stripSize[s] = 0u;
                    if (info[s].changed == 0u) continue;
                    outPlan->packedStrips[changedCnt++] = s;
                    if (s < 32u) maskLo |= (1u << s); else maskHi |= (1u << (s - 32u));
                    uint route = plans[s].route;
                    uint sz = compactSizes[s];
                    bool isGPU = (route >= 2u && route <= 9u && route != 7u && sz > 0u);
                    bool eligibleStash = bit45(params.eligibleStashLo, params.eligibleStashHi, s);
                    if (!isGPU || reuseSlots[s] >= 0 || eligibleStash) {
                        canPack = false;
                    } else if (canPack) {
                        if (cursor + 4u + sz > params.wireSlabCap) {
                            canPack = false;
                        } else {
                            outPlan->stripOffset[s] = cursor + 4u;
                            outPlan->stripSize[s] = sz;
                            cursor += 4u + sz;
                        }
                    }
                }
                if (canPack && changedCnt > 0u && cursor >= 65536u) {
                    outPlan->packed = 1u;
                    outPlan->totalBytes = cursor;
                    outPlan->changedCount = changedCnt;
                    wireOut[0] = 'D'; wireOut[1] = 'R'; wireOut[2] = '2'; wireOut[3] = '0';
                    uint fHi = params.frameNumHi, fLo = params.frameNumLo;
                    wireOut[4]  = uchar((fHi >> 24u) & 0xFFu); wireOut[5]  = uchar((fHi >> 16u) & 0xFFu);
                    wireOut[6]  = uchar((fHi >> 8u)  & 0xFFu); wireOut[7]  = uchar(fHi & 0xFFu);
                    wireOut[8]  = uchar((fLo >> 24u) & 0xFFu); wireOut[9]  = uchar((fLo >> 16u) & 0xFFu);
                    wireOut[10] = uchar((fLo >> 8u)  & 0xFFu); wireOut[11] = uchar(fLo & 0xFFu);
                    wireOut[12] = uchar((maskHi >> 24u) & 0xFFu); wireOut[13] = uchar((maskHi >> 16u) & 0xFFu);
                    wireOut[14] = uchar((maskHi >> 8u)  & 0xFFu); wireOut[15] = uchar(maskHi & 0xFFu);
                    wireOut[16] = uchar((maskLo >> 24u) & 0xFFu); wireOut[17] = uchar((maskLo >> 16u) & 0xFFu);
                    wireOut[18] = uchar((maskLo >> 8u)  & 0xFFu); wireOut[19] = uchar(maskLo & 0xFFu);
                    indArgs[7] = { 4u, changedCnt, 1u, 0u };
                } else {
                    outPlan->packed = 0u;
                    outPlan->totalBytes = 0u;
                    outPlan->changedCount = changedCnt;
                    indArgs[7] = { 0u, 0u, 0u, 0u };
                }
            }

            // =========================================================================
            // 16B. Indirect DR20 Wire Pack Copy (4 x changedCnt TGs)
            // =========================================================================
            kernel void enc_pack_wire_auto(
                device const uchar *compactOut [[buffer(0)]],
                device uchar *wireOut [[buffer(1)]],
                device const WirePackPlan *plan [[buffer(2)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]]
            ) {
                uint s = plan->packedStrips[tgid.y];
                uint sz = plan->stripSize[s];
                uint off = plan->stripOffset[s];
                if (tgid.x == 0u && tid == 0u) {
                    wireOut[off - 4u] = uchar((sz >> 24u) & 0xFFu);
                    wireOut[off - 3u] = uchar((sz >> 16u) & 0xFFu);
                    wireOut[off - 2u] = uchar((sz >> 8u)  & 0xFFu);
                    wireOut[off - 1u] = uchar(sz & 0xFFu);
                }
                device const uchar *src = compactOut + s * STRIP_BYTES;
                device uchar *dst = wireOut + off;
                uint gTid = tgid.x * 256u + tid;
                uint n4 = sz >> 2u;
                for (uint i = gTid; i < n4; i += 1024u) {
                    *reinterpret_cast<device packed_uchar4 *>(dst + i * 4u) =
                        *reinterpret_cast<device const packed_uchar4 *>(src + i * 4u);
                }
                uint tail = n4 << 2u;
                if (tail + gTid < sz) dst[tail + gTid] = src[tail + gTid];
            }
            """

        init?() {
            guard F.width == 5120, F.height == 2880, F.rows == 64, F.count == 45, F.pitch == 5120 * 4,
                  let device = MTLCreateSystemDefaultDevice(), device.hasUnifiedMemory,
                  let queue = device.makeCommandQueue(),
                  let library = try? device.makeLibrary(source: Self.metalSource, options: nil)
            else { return nil }

            func pso(_ name: String) -> MTLComputePipelineState? {
                library.makeFunction(name: name).flatMap { try? device.makeComputePipelineState(function: $0) }
            }
            guard let diffTilesPSO = pso("enc_diff_tiles"),
                  diffTilesPSO.threadExecutionWidth == 32,
                  let fingerprintPSO = pso("enc_fingerprint"),
                  let cacheMatchPSO = pso("enc_cache_match"),
                  let motionSearchPSO = pso("enc_motion_search"),
                  let motionHintPSO = pso("enc_motion_hint"),
                  let motionEvalPSO = pso("enc_motion_eval"),
                  let classifyPlanPSO = pso("enc_classify_plan"),
                  let classifyPSO = pso("enc_classify_changed"),
                  let routeStripsPSO = pso("enc_route_strips"),
                  let motionPackPSO = pso("enc_motion_pack"),
                  let refCopyPSO = pso("enc_ref_copy"),
                  let rankHistPSO = pso("enc_photo_rank_hist"),
                  let photoEncodePSO = pso("enc_photo_encode_blocks"),
                  let ycocg422PrepPSO = pso("enc_ycocg422_prep"),
                  let chroma422PSO = pso("enc_chroma422_blocks"),
                  let ycocg420PrepPSO = pso("enc_ycocg420_prep"),
                  let chroma420PSO = pso("enc_chroma420_blocks"),
                  let compactPSO = pso("enc_compact_strips"),
                  let packWirePlanPSO = pso("enc_pack_wire_plan"),
                  let packWireAutoPSO = pso("enc_pack_wire_auto")
            else { return nil }

            func shared(_ bytes: Int) -> MTLBuffer? {
                device.makeBuffer(length: max(256, bytes), options: .storageModeShared)
            }
            guard let stripInfoBuf = shared(F.count * MemoryLayout<StripInfo>.stride),
                  let cacheMetaBuf = shared(Self.maxCacheSlots * MemoryLayout<CacheMeta>.stride),
                  let reuseSlotsBuf = shared(F.count * 4),
                  let skipMotionBuf = shared(F.count * 4),
                  let votesBuf = shared(F.count * MemoryLayout<MotionVote>.stride),
                  let hintBuf = shared(MemoryLayout<MotionHint>.stride),
                  let plansBuf = shared(F.count * MemoryLayout<MotionPlanGPU>.stride),
                  let indirectArgsBuf = shared(16 * 16),
                  let dispatchListsBuf = shared(7 * F.count * 4),
                  let dirtyResBuf = shared(F.count * Self.maxMotionDirtyTiles * Self.motionTileWords * 4),
                  let rankHistBuf = shared(F.count * 384),
                  let rankMapBuf = shared(F.count * 3072),
                  let rankOkBuf = shared(F.count * 4),
                  let ycocgBuf = device.makeBuffer(length: F.count * F.rows * (F.width / 2) * 4, options: .storageModePrivate),
                  let blockOutBuf = shared(F.count * Self.maxBlocksPerStrip * Self.blockStride),
                  let blockSizesBuf = shared(F.count * Self.maxBlocksPerStrip * 4),
                  let compactOutBuf = shared(F.count * F.stripBytes),
                  let compactSizesBuf = shared(F.count * 4),
                  let wirePlanBuf = shared(MemoryLayout<WirePackPlan>.stride),
                  let dummyBuf = shared(256)
            else { return nil }

            self.device = device
            self.queue = queue
            self.diffTilesPSO = diffTilesPSO
            self.diffTilesVec4PSO = pso("enc_diff_tiles_vec4").flatMap { $0.threadExecutionWidth == 32 ? $0 : nil }
            self.fingerprintPSO = fingerprintPSO
            self.cacheMatchPSO = cacheMatchPSO
            self.motionSearchPSO = motionSearchPSO
            self.motionHintPSO = motionHintPSO
            self.motionEvalPSO = motionEvalPSO
            self.classifyPlanPSO = classifyPlanPSO
            self.classifyPSO = classifyPSO
            self.routeStripsPSO = routeStripsPSO
            self.motionPackPSO = motionPackPSO
            self.refCopyPSO = refCopyPSO
            self.rankHistPSO = rankHistPSO
            self.photoEncodePSO = photoEncodePSO
            self.ycocg422PrepPSO = ycocg422PrepPSO
            self.chroma422PSO = chroma422PSO
            self.ycocg420PrepPSO = ycocg420PrepPSO
            self.chroma420PSO = chroma420PSO
            self.compactPSO = compactPSO
            self.packWirePlanPSO = packWirePlanPSO
            self.packWireAutoPSO = packWireAutoPSO
            self.stripInfoBuf = stripInfoBuf
            self.cacheMetaBuf = cacheMetaBuf
            self.reuseSlotsBuf = reuseSlotsBuf
            self.skipMotionBuf = skipMotionBuf
            self.votesBuf = votesBuf
            self.hintBuf = hintBuf
            self.plansBuf = plansBuf
            self.indirectArgsBuf = indirectArgsBuf
            self.dispatchListsBuf = dispatchListsBuf
            self.dirtyResBuf = dirtyResBuf
            self.rankHistBuf = rankHistBuf
            self.rankMapBuf = rankMapBuf
            self.rankOkBuf = rankOkBuf
            self.ycocgBuf = ycocgBuf
            self.blockOutBuf = blockOutBuf
            self.blockSizesBuf = blockSizesBuf
            self.compactOutBuf = compactOutBuf
            self.compactSizesBuf = compactSizesBuf
            self.wirePlanBuf = wirePlanBuf
            self.dummyBuf = dummyBuf
        }

        private func refBuffer(_ ptr: UnsafeMutableRawPointer) -> MTLBuffer? {
            if let b = refBuffers[ptr] { return b }
            let b = device.makeBuffer(bytesNoCopy: ptr, length: F.stripBytes * F.count,
                                      options: .storageModeShared, deallocator: nil)
            refBuffers[ptr] = b
            return b
        }

        private func cacheBuffer(_ cache: HostStripCache?) -> MTLBuffer? {
            guard let cache, cache.count <= Self.maxCacheSlots else { return nil }
            if cacheBufferPtr == cache.rawStorage, let existing = cacheStorageBuf { return existing }
            guard let b = device.makeBuffer(bytesNoCopy: cache.rawStorage, length: cache.storageBytes,
                                            options: .storageModeShared, deallocator: nil)
            else { return nil }
            cacheBufferPtr = cache.rawStorage
            cacheStorageBuf = b
            syncedCacheVersion = .max
            return b
        }

        func clearTextures() { textures.removeAll() }

        private func texture(for surface: IOSurfaceRef) -> BoundTex? {
            let id = IOSurfaceGetID(surface)
            if id != 0, var bound = textures[id] {
                bound.lastRun = runs
                textures[id] = bound
                return bound
            }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Uint, width: F.width, height: F.height,
                                                             mipmapped: false)
            d.usage = [.shaderRead]
            d.storageMode = .shared
            guard let t = device.makeTexture(descriptor: d, iosurface: surface, plane: 0) else { return nil }
            var t4: MTLTexture?
            if diffTilesVec4PSO != nil {
                let d4 = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Uint, width: F.width / 4, height: F.height,
                                                                  mipmapped: false)
                d4.usage = [.shaderRead]
                d4.storageMode = .shared
                t4 = device.makeTexture(descriptor: d4, iosurface: surface, plane: 0)
            }
            let bound = BoundTex(texture: t, texture4: t4, lastRun: runs)
            if id != 0 {
                textures = textures.filter { runs - $0.value.lastRun <= 180 }
                while textures.count >= 32, let oldest = textures.min(by: { $0.value.lastRun < $1.value.lastRun }) {
                    textures.removeValue(forKey: oldest.key)
                }
                textures[id] = bound
                lastWasCold = true
            }
            return bound
        }

        struct FrameResult {
            let stripInfo: UnsafePointer<StripInfo>
            let reuseSlots: UnsafePointer<Int32>
            let hint: MotionHint
            let plans: UnsafePointer<MotionPlanGPU>
            let dirtyResiduals: UnsafeRawPointer
            let compactOut: UnsafeRawPointer
            let compactSizes: UnsafePointer<UInt32>
            let wirePacked: Bool
            let wireTotalBytes: Int
            let wireStripOffsets: [UInt32]
        }

        func runFrame(
            pixel: CVPixelBuffer,
            diffSrc: UnsafeMutableRawPointer,
            prevRef: UnsafeMutableRawPointer,
            nextRef: UnsafeMutableRawPointer,
            rawPrev: UnsafeMutableRawPointer?,
            cache: HostStripCache?,
            hasPrev: Bool,
            depth8: Bool,
            motionCopies: Bool,
            photoEnabled: Bool,
            photoRank: Bool,
            chromaEnabled: Bool,
            predict420: Bool,
            chromaTiles: Bool,
            qualityMode: RetinaQualityMode,
            lastMask: UInt64,
            forcedChangedMask: UInt64,
            prevChromaMask: UInt64,
            eligibleStashMask: UInt64,
            frameNumber: UInt64,
            recentScrolls: [(x: Int, y: Int)],
            skipMotion: [Bool],
            wireOutBuffer: MTLBuffer?
        ) -> FrameResult? {
            defer { _fixLifetime(pixel) }
            guard let surfaceRef = CVPixelBufferGetIOSurface(pixel) else { return nil }
            let surface = surfaceRef.takeUnretainedValue()
            guard IOSurfaceGetPlaneCount(surface) == 0, IOSurfaceGetBytesPerElement(surface) == 4,
                  IOSurfaceGetBytesPerRow(surface) == F.pitch, IOSurfaceGetWidth(surface) == F.width,
                  IOSurfaceGetHeight(surface) == F.height, IOSurfaceGetAllocSize(surface) >= F.pitch * F.height,
                  let diffBuf = refBuffer(diffSrc), let prevBuf = refBuffer(prevRef), let nextBuf = refBuffer(nextRef)
            else { return nil }
            let rawBuf = rawPrev.flatMap { refBuffer($0) } ?? nextBuf
            let cBuf = cacheBuffer(cache)
            let activeCacheCount = (cBuf != nil ? (cache?.count ?? 0) : 0)

            if let cache, activeCacheCount > 0, syncedCacheVersion != cache.version {
                let meta = cacheMetaBuf.contents().assumingMemoryBound(to: CacheMeta.self)
                for i in 0..<activeCacheCount {
                    let fp = cache.fingerprints[i]
                    meta[i] = CacheMeta(valid: cache.valid[i] ? 1 : 0,
                                        fpLo: UInt32(truncatingIfNeeded: fp),
                                        fpHi: UInt32(truncatingIfNeeded: fp >> 32), pad: 0)
                }
                syncedCacheVersion = cache.version
            }

            runs += 1
            lastWasCold = runs <= 2
            guard let bound = texture(for: surface),
                  let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else { return nil }
            let tex = bound.texture

            memset(stripInfoBuf.contents(), 0, F.count * MemoryLayout<StripInfo>.stride)
            let reusePtr = reuseSlotsBuf.contents().assumingMemoryBound(to: Int32.self)
            for i in 0..<F.count { reusePtr[i] = -1 }
            let skipPtr = skipMotionBuf.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<F.count { skipPtr[i] = skipMotion[i] ? 1 : 0 }
            let hintPtr = hintBuf.contents().assumingMemoryBound(to: MotionHint.self)
            hintPtr[0] = MotionHint(hintX: 0, hintY: 0, movedX: 0, movedY: 0)

            let modeId: UInt32
            switch qualityMode {
            case .lossless444: modeId = 0
            case .smart422: modeId = 1
            case .smart420, .smart420LowBandwidth: modeId = 2
            case .chroma422: modeId = 3
            case .chroma420: modeId = 4
            }

            let g0: (x: Int, y: Int) = recentScrolls.count > 0 ? recentScrolls[0] : (0, 0)
            let g1: (x: Int, y: Int) = recentScrolls.count > 1 ? recentScrolls[1] : (0, 0)
            let g2: (x: Int, y: Int) = recentScrolls.count > 2 ? recentScrolls[2] : (0, 0)

            var params = FrameParams()
            params.hasPrev = hasPrev ? 1 : 0
            params.depth8 = depth8 ? 1 : 0
            params.motionCopies = motionCopies ? 1 : 0
            params.photoEnabled = photoEnabled ? 1 : 0
            params.photoRank = photoRank ? 1 : 0
            params.chromaEnabled = chromaEnabled ? 1 : 0
            params.predict420 = predict420 ? 1 : 0
            params.mergeChroma = qualityMode == .smart420LowBandwidth ? 1 : 0
            params.chromaTiles = chromaTiles ? 1 : 0
            params.qualityMode = modeId
            params.writeRawPrev = rawPrev != nil ? 1 : 0
            params.cacheCount = UInt32(activeCacheCount)
            params.lastMaskLo = UInt32(truncatingIfNeeded: lastMask)
            params.lastMaskHi = UInt32(truncatingIfNeeded: lastMask >> 32)
            params.forceLo = UInt32(truncatingIfNeeded: forcedChangedMask)
            params.forceHi = UInt32(truncatingIfNeeded: forcedChangedMask >> 32)
            params.prevChromaLo = UInt32(truncatingIfNeeded: prevChromaMask)
            params.prevChromaHi = UInt32(truncatingIfNeeded: prevChromaMask >> 32)
            params.eligibleStashLo = UInt32(truncatingIfNeeded: eligibleStashMask)
            params.eligibleStashHi = UInt32(truncatingIfNeeded: eligibleStashMask >> 32)
            params.frameNumLo = UInt32(truncatingIfNeeded: frameNumber)
            params.frameNumHi = UInt32(truncatingIfNeeded: frameNumber >> 32)
            params.wireSlabCap = UInt32(wireOutBuffer?.length ?? 0)
            params.guessCount = UInt32(min(recentScrolls.count, 3))
            params.guess0X = Int32(g0.x)
            params.guess0Y = Int32(g0.y)
            params.guess1X = Int32(g1.x)
            params.guess1Y = Int32(g1.y)
            params.guess2X = Int32(g2.x)
            params.guess2Y = Int32(g2.y)
            let pLen = MemoryLayout<FrameParams>.stride

            // 1. Tile-early-exit diff + exact 1800-tile equality (+ forced mask).
            if let vec4PSO = diffTilesVec4PSO, let tex4 = bound.texture4 {
                enc.setComputePipelineState(vec4PSO)
                enc.setTexture(tex4, index: 0)
            } else {
                enc.setComputePipelineState(diffTilesPSO)
                enc.setTexture(tex, index: 0)
            }
            enc.setBuffer(diffBuf, offset: 0, index: 0)
            enc.setBuffer(stripInfoBuf, offset: 0, index: 1)
            enc.setBytes(&params, length: pLen, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 40, height: F.count, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            // 2. Strip cache fingerprinting & GPU exact-match REUSE.
            if activeCacheCount > 0 {
                enc.setComputePipelineState(fingerprintPSO)
                enc.setTexture(tex, index: 0)
                enc.setBuffer(stripInfoBuf, offset: 0, index: 0)
                enc.setBytes(&params, length: pLen, index: 1)
                enc.dispatchThreads(MTLSize(width: F.count, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                if hasPrev, let cBuf {
                    enc.setComputePipelineState(cacheMatchPSO)
                    enc.setTexture(tex, index: 0)
                    enc.setBuffer(stripInfoBuf, offset: 0, index: 0)
                    enc.setBuffer(cacheMetaBuf, offset: 0, index: 1)
                    enc.setBuffer(cBuf, offset: 0, index: 2)
                    enc.setBuffer(reuseSlotsBuf, offset: 0, index: 3)
                    enc.setBytes(&params, length: pLen, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: F.count, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }

            // 3. Motion search (with recentScrolls fast-path) + GPU majority-vote hint + shifted-exact eval.
            if hasPrev && motionCopies {
                enc.setComputePipelineState(motionSearchPSO)
                enc.setTexture(tex, index: 0)
                enc.setBuffer(prevBuf, offset: 0, index: 0)
                enc.setBuffer(diffBuf, offset: 0, index: 1)
                enc.setBuffer(stripInfoBuf, offset: 0, index: 2)
                enc.setBuffer(reuseSlotsBuf, offset: 0, index: 3)
                enc.setBuffer(skipMotionBuf, offset: 0, index: 4)
                enc.setBuffer(votesBuf, offset: 0, index: 5)
                enc.setBytes(&params, length: pLen, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: F.count, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                enc.setComputePipelineState(motionHintPSO)
                enc.setBuffer(stripInfoBuf, offset: 0, index: 0)
                enc.setBuffer(reuseSlotsBuf, offset: 0, index: 1)
                enc.setBuffer(votesBuf, offset: 0, index: 2)
                enc.setBuffer(hintBuf, offset: 0, index: 3)
                enc.setBytes(&params, length: pLen, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            }

            enc.setComputePipelineState(motionEvalPSO)
            enc.setTexture(tex, index: 0)
            enc.setBuffer(prevBuf, offset: 0, index: 0)
            enc.setBuffer(diffBuf, offset: 0, index: 1)
            enc.setBuffer(stripInfoBuf, offset: 0, index: 2)
            enc.setBuffer(votesBuf, offset: 0, index: 3)
            enc.setBuffer(hintBuf, offset: 0, index: 4)
            enc.setBuffer(reuseSlotsBuf, offset: 0, index: 5)
            enc.setBuffer(plansBuf, offset: 0, index: 6)
            enc.setBytes(&params, length: pLen, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: F.count, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            // 4. Indirect Smart Sharp Text classifier (0 TGs on pure scrolls & typing!).
            if chromaEnabled && qualityMode.usesChroma && qualityMode.protectsText {
                enc.setComputePipelineState(classifyPlanPSO)
                enc.setBuffer(stripInfoBuf, offset: 0, index: 0)
                enc.setBuffer(reuseSlotsBuf, offset: 0, index: 1)
                enc.setBuffer(plansBuf, offset: 0, index: 2)
                enc.setBuffer(dispatchListsBuf, offset: 0, index: 3)
                enc.setBuffer(indirectArgsBuf, offset: 0, index: 4)
                enc.setBytes(&params, length: pLen, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

                enc.setComputePipelineState(classifyPSO)
                enc.setTexture(tex, index: 0)
                enc.setBuffer(diffBuf, offset: 0, index: 0)
                enc.setBuffer(stripInfoBuf, offset: 0, index: 1)
                enc.setBuffer(reuseSlotsBuf, offset: 0, index: 2)
                enc.setBuffer(plansBuf, offset: 0, index: 3)
                enc.setBuffer(dispatchListsBuf, offset: 0, index: 4)
                enc.setBytes(&params, length: pLen, index: 5)
                enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indClassify,
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            }

            // 5. Strip routing + compact indirect dispatch list builder.
            enc.setComputePipelineState(routeStripsPSO)
            enc.setBuffer(stripInfoBuf, offset: 0, index: 0)
            enc.setBuffer(reuseSlotsBuf, offset: 0, index: 1)
            enc.setBuffer(plansBuf, offset: 0, index: 2)
            enc.setBuffer(dispatchListsBuf, offset: 0, index: 3)
            enc.setBuffer(indirectArgsBuf, offset: 0, index: 4)
            enc.setBuffer(compactSizesBuf, offset: 0, index: 5)
            enc.setBytes(&params, length: pLen, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

            // 6. Indirect motion dirty-tile residual pack.
            if hasPrev && motionCopies {
                enc.setComputePipelineState(motionPackPSO)
                enc.setTexture(tex, index: 0)
                enc.setBuffer(prevBuf, offset: 0, index: 0)
                enc.setBuffer(plansBuf, offset: 0, index: 1)
                enc.setBuffer(dispatchListsBuf, offset: 0, index: 2)
                enc.setBuffer(dirtyResBuf, offset: 0, index: 3)
                enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indMotionPack,
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            }

            // 7. Indirect ref carry/REUSE/motion/lossless copy (only touched strips!).
            enc.setComputePipelineState(refCopyPSO)
            enc.setTexture(tex, index: 0)
            enc.setBuffer(prevBuf, offset: 0, index: 0)
            enc.setBuffer(nextBuf, offset: 0, index: 1)
            enc.setBuffer(rawBuf, offset: 0, index: 2)
            enc.setBuffer(cBuf ?? dummyBuf, offset: 0, index: 3)
            enc.setBuffer(stripInfoBuf, offset: 0, index: 4)
            enc.setBuffer(reuseSlotsBuf, offset: 0, index: 5)
            enc.setBuffer(plansBuf, offset: 0, index: 6)
            enc.setBuffer(dispatchListsBuf, offset: 0, index: 7)
            enc.setBytes(&params, length: pLen, index: 8)
            enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indRefCopy,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

            // 8. Indirect Tag 8 RetinaPhoto rank histogram + block encode (0 TGs on pure video/typing!).
            let mayEmitPhoto = photoEnabled && !(chromaEnabled && qualityMode.usesChroma && !qualityMode.protectsText)
            if mayEmitPhoto {
                if !depth8 && photoRank {
                    enc.setComputePipelineState(rankHistPSO)
                    enc.setTexture(tex, index: 0)
                    enc.setBuffer(dispatchListsBuf, offset: 0, index: 0)
                    enc.setBuffer(rankHistBuf, offset: 0, index: 1)
                    enc.setBuffer(rankMapBuf, offset: 0, index: 2)
                    enc.setBuffer(rankOkBuf, offset: 0, index: 3)
                    enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indRankHist,
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                enc.setComputePipelineState(photoEncodePSO)
                enc.setTexture(tex, index: 0)
                enc.setBuffer(plansBuf, offset: 0, index: 0)
                enc.setBuffer(dispatchListsBuf, offset: 0, index: 1)
                enc.setBuffer(rankMapBuf, offset: 0, index: 2)
                enc.setBuffer(rankOkBuf, offset: 0, index: 3)
                enc.setBuffer(blockOutBuf, offset: 0, index: 4)
                enc.setBuffer(blockSizesBuf, offset: 0, index: 5)
                enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indPhotoEncode,
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            // 9. Indirect Tag 9 RetinaChroma (0 TGs on scrolling/typing/desktop!).
            if chromaEnabled && qualityMode.usesChroma {
                if !qualityMode.is420 {
                    enc.setComputePipelineState(ycocg422PrepPSO)
                    enc.setTexture(tex, index: 0)
                    enc.setBuffer(plansBuf, offset: 0, index: 0)
                    enc.setBuffer(dispatchListsBuf, offset: 0, index: 1)
                    enc.setBuffer(ycocgBuf, offset: 0, index: 2)
                    enc.setBuffer(nextBuf, offset: 0, index: 3)
                    enc.setBytes(&params, length: pLen, index: 4)
                    enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indYcocgPrep,
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

                    enc.setComputePipelineState(chroma422PSO)
                    enc.setBuffer(ycocgBuf, offset: 0, index: 0)
                    enc.setBuffer(plansBuf, offset: 0, index: 1)
                    enc.setBuffer(dispatchListsBuf, offset: 0, index: 2)
                    enc.setBuffer(blockOutBuf, offset: 0, index: 3)
                    enc.setBuffer(blockSizesBuf, offset: 0, index: 4)
                    enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indChromaBlocks,
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                } else {
                    enc.setComputePipelineState(ycocg420PrepPSO)
                    enc.setTexture(tex, index: 0)
                    enc.setBuffer(plansBuf, offset: 0, index: 0)
                    enc.setBuffer(dispatchListsBuf, offset: 0, index: 1)
                    enc.setBuffer(ycocgBuf, offset: 0, index: 2)
                    enc.setBuffer(nextBuf, offset: 0, index: 3)
                    enc.setBytes(&params, length: pLen, index: 4)
                    enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indYcocgPrep,
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

                    enc.setComputePipelineState(chroma420PSO)
                    enc.setBuffer(ycocgBuf, offset: 0, index: 0)
                    enc.setBuffer(plansBuf, offset: 0, index: 1)
                    enc.setBuffer(dispatchListsBuf, offset: 0, index: 2)
                    enc.setBuffer(blockOutBuf, offset: 0, index: 3)
                    enc.setBuffer(blockSizesBuf, offset: 0, index: 4)
                    enc.setBytes(&params, length: pLen, index: 5)
                    enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indChromaBlocks,
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            }

            // 10. Indirect compaction + indirect direct DR20 wire pack!
            if photoEnabled || (chromaEnabled && qualityMode.usesChroma) {
                enc.setComputePipelineState(compactPSO)
                enc.setBuffer(plansBuf, offset: 0, index: 0)
                enc.setBuffer(dispatchListsBuf, offset: 0, index: 1)
                enc.setBuffer(rankHistBuf, offset: 0, index: 2)
                enc.setBuffer(rankOkBuf, offset: 0, index: 3)
                enc.setBuffer(blockOutBuf, offset: 0, index: 4)
                enc.setBuffer(blockSizesBuf, offset: 0, index: 5)
                enc.setBuffer(compactOutBuf, offset: 0, index: 6)
                enc.setBuffer(compactSizesBuf, offset: 0, index: 7)
                enc.setBytes(&params, length: pLen, index: 8)
                enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indCompact,
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                if let wireOutBuffer {
                    enc.setComputePipelineState(packWirePlanPSO)
                    enc.setBuffer(stripInfoBuf, offset: 0, index: 0)
                    enc.setBuffer(reuseSlotsBuf, offset: 0, index: 1)
                    enc.setBuffer(plansBuf, offset: 0, index: 2)
                    enc.setBuffer(compactSizesBuf, offset: 0, index: 3)
                    enc.setBuffer(wireOutBuffer, offset: 0, index: 4)
                    enc.setBuffer(wirePlanBuf, offset: 0, index: 5)
                    enc.setBuffer(indirectArgsBuf, offset: 0, index: 6)
                    enc.setBytes(&params, length: pLen, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

                    enc.setComputePipelineState(packWireAutoPSO)
                    enc.setBuffer(compactOutBuf, offset: 0, index: 0)
                    enc.setBuffer(wireOutBuffer, offset: 0, index: 1)
                    enc.setBuffer(wirePlanBuf, offset: 0, index: 2)
                    enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indPackWire,
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            } else {
                wirePlanBuf.contents().assumingMemoryBound(to: UInt32.self)[0] = 0
            }

            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { return nil }

            let wp = wirePlanBuf.contents().assumingMemoryBound(to: WirePackPlan.self).pointee
            var offsets = [UInt32](repeating: 0, count: F.count)
            if wp.packed != 0 {
                withUnsafeBytes(of: wp.stripOffset) { raw in
                    let src = raw.bindMemory(to: UInt32.self)
                    for i in 0..<F.count { offsets[i] = src[i] }
                }
            }

            return FrameResult(
                stripInfo: stripInfoBuf.contents().assumingMemoryBound(to: StripInfo.self),
                reuseSlots: reuseSlotsBuf.contents().assumingMemoryBound(to: Int32.self),
                hint: hintBuf.contents().assumingMemoryBound(to: MotionHint.self).pointee,
                plans: plansBuf.contents().assumingMemoryBound(to: MotionPlanGPU.self),
                dirtyResiduals: UnsafeRawPointer(dirtyResBuf.contents()),
                compactOut: UnsafeRawPointer(compactOutBuf.contents()),
                compactSizes: compactSizesBuf.contents().assumingMemoryBound(to: UInt32.self),
                wirePacked: wp.packed != 0,
                wireTotalBytes: Int(wp.totalBytes),
                wireStripOffsets: offsets
            )
        }
    }

    /// Adaptive GPU encode policy: keeps the Apple Silicon GPU encoder active unless sustained active GPU
    /// contention (5 consecutive active frames > 30 ms arriving within 150 ms of each other) threatens 60 fps.
    /// Idle power-rail wake frames (dt > 150 ms since the previous GPU run) are never treated as contention,
    /// and recovery probes run 2 consecutive frames so frame 1 wakes GPU clocks and frame 2 measures warm speed.
    struct RetinaGPUEncodePolicy {
        private(set) var gpuMs: Double?
        private(set) var usingGPU = true
        private var consecutiveSlow = 0
        private var countdown = 0
        private var probeFramesLeft = 0
        private var backoff = 60
        private var lastActiveAt: Double = -1

        mutating func useGPU() -> Bool {
            if usingGPU { return true }
            if probeFramesLeft > 0 {
                probeFramesLeft -= 1
                return true
            }
            countdown -= 1
            if countdown <= 0 {
                countdown = backoff
                probeFramesLeft = 1  // run 2 consecutive probe frames: frame 1 wakes clocks, frame 2 measures warm
                return true
            }
            return false
        }

        mutating func record(ms: Double, failed: Bool, now: Double) {
            let dt = lastActiveAt >= 0 ? (now - lastActiveAt) : 1.0
            lastActiveAt = now
            if failed {
                usingGPU = false
                consecutiveSlow = 0
                probeFramesLeft = 0
                countdown = backoff
                backoff = min(backoff * 2, 240)
                return
            }
            // Idle gap (> 150 ms since previous GPU frame): GPU woke from power-gating sleep; do not penalize!
            let wasIdleWake = dt > 0.15
            if wasIdleWake {
                consecutiveSlow = 0
                if ms <= 20.0 {
                    gpuMs = gpuMs.map { $0 + (ms - $0) * 0.2 } ?? ms
                    if !usingGPU {
                        usingGPU = true
                        probeFramesLeft = 0
                        backoff = 60
                    }
                }
                return
            }
            if ms > 30.0 {
                consecutiveSlow += 1
                if (!usingGPU && probeFramesLeft == 0) || consecutiveSlow >= 5 {
                    usingGPU = false
                    consecutiveSlow = 0
                    probeFramesLeft = 0
                    countdown = backoff
                    backoff = min(backoff * 2, 240)
                    return
                }
            } else {
                consecutiveSlow = 0
                gpuMs = gpuMs.map { $0 + (ms - $0) * 0.2 } ?? ms
                if !usingGPU && ms <= 20.0 {
                    usingGPU = true
                    probeFramesLeft = 0
                    backoff = 60
                }
            }
        }

        var summary: String {
            String(format: "GPU-enc %@ %.1f ms", usingGPU ? "ON" : "CPU-fallback", gpuMs ?? -1)
        }
    }
#endif
