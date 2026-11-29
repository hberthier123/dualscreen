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
            /// In the dirty tiles: row segments of one tile (128 px) that hold five or more narrow strokes.
            var dirtyHasNarrowStrokes: UInt32
            var fpLo: UInt32
            var fpHi: UInt32
            /// In the dirty tiles: sharp chroma edges among pixels that did not change (coloured UI at rest beside
            /// whatever is moving).
            var dirtyStaticChroma: UInt32
            var reserved: UInt32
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
            var dirtyHintLo: UInt32 = 0xFFFF_FFFF
            var dirtyHintHi: UInt32 = 0x0000_1FFF
            var motionV2: UInt32 = 0
            /// Strips that have changed like a video for `RetinaEncoder.videoFrames` frames (see `dirty_text_or_ui`).
            var sustainedLo: UInt32 = 0
            var sustainedHi: UInt32 = 0
            /// Forced strips that must not go out as chroma: the display holds them as chroma and they are at rest.
            var exactLo: UInt32 = 0
            var exactHi: UInt32 = 0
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
        private static let indMotionV2     = 9 * 16

        static let maxBlocksPerStrip = 160
        static let blockStride = 8208  // >= 8 + 32 * 256 (8200), 16-byte aligned
        static let maxMotionDirtyTiles = 20
        static let motionTileWords = 128 * 64  // 8192 words = 32 KB
        static let maxCacheSlots = 128

        let device: MTLDevice
        private let queue: MTLCommandQueue
        private let iosurfaceFencePSO: MTLComputePipelineState
        private let keepalivePSO: MTLComputePipelineState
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
        private let motionV2BlocksPSO: MTLComputePipelineState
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
        private let cacheRowFPBuf: MTLBuffer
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

        private var residencyStorage: AnyObject?
        private var metal4Storage: AnyObject?
        private struct BoundWire { let buffer: MTLBuffer; let residencySet: AnyObject? }
        private var boundWireBuffers = [BoundWire]()
        private var refBuffers = [UnsafeMutableRawPointer: MTLBuffer]()
        private var cacheBufferPtr: UnsafeMutableRawPointer?
        private var cacheStorageBuf: MTLBuffer?
        private var syncedCacheVersion: UInt64 = .max
        private struct BoundTex { let texture: MTLTexture; let texture4: MTLTexture; let residencySet: AnyObject?; var lastRun: Int }
        private var textures = [IOSurfaceID: BoundTex]()
        private var runs = 0
        private(set) var lastWasCold = true
        /// True when this encoder runs on a native Metal 4 command queue (`MTL4CommandQueue` + explicit residency).
        var usesMetal4: Bool { metal4Storage != nil }

        @available(macOS 15.0, *)
        private final class ResidencyTracker {
            let set: MTLResidencySet
            private var tracked = Set<ObjectIdentifier>()
            private var dirty = false

            init?(device: MTLDevice) {
                let desc = MTLResidencySetDescriptor()
                desc.label = "DualScreen.RetinaGPUEncoder.Core"
                desc.initialCapacity = 48
                guard let set = try? device.makeResidencySet(descriptor: desc) else { return nil }
                self.set = set
            }

            static func makeOneShot(device: MTLDevice, label: String, allocations: [MTLAllocation]) -> MTLResidencySet? {
                let desc = MTLResidencySetDescriptor()
                desc.label = label
                desc.initialCapacity = max(2, allocations.count)
                guard let set = try? device.makeResidencySet(descriptor: desc) else { return nil }
                for a in allocations { set.addAllocation(a) }
                set.commit()
                return set
            }

            static func releaseOneShot(_ obj: AnyObject?) {
                guard let set = obj as? MTLResidencySet else { return }
                set.removeAllAllocations()
                set.commit()
            }

            func add(_ allocation: MTLAllocation) {
                if tracked.insert(ObjectIdentifier(allocation as AnyObject)).inserted {
                    set.addAllocation(allocation)
                    dirty = true
                }
            }

            func remove(_ allocation: MTLAllocation) {
                if tracked.remove(ObjectIdentifier(allocation as AnyObject)) != nil {
                    set.removeAllocation(allocation)
                    dirty = true
                }
            }

            func commitIfNeeded() {
                guard dirty else { return }
                set.commit()
                dirty = false
            }

            func attach(to queue: MTLCommandQueue) {
                commitIfNeeded()
                set.requestResidency()
                queue.addResidencySet(set)
            }

            func detach(from queue: MTLCommandQueue) {
                queue.removeResidencySet(set)
                tracked.removeAll()
                set.removeAllAllocations()
                set.commit()
                set.endResidency()
                dirty = false
            }

            #if compiler(>=6.2)
            @available(macOS 26.0, *)
            func attach(to queue: MTL4CommandQueue) {
                commitIfNeeded()
                set.requestResidency()
                queue.addResidencySet(set)
            }

            @available(macOS 26.0, *)
            func detach(from queue: MTL4CommandQueue) {
                queue.removeResidencySet(set)
                tracked.removeAll()
                set.removeAllAllocations()
                set.commit()
                set.endResidency()
                dirty = false
            }
            #endif
        }

        #if compiler(>=6.2)
        @available(macOS 26.0, *)
        private final class Metal4State: @unchecked Sendable {
            let queue: MTL4CommandQueue
            let allocator: MTL4CommandAllocator
            let commandBuffer: MTL4CommandBuffer
            let argTable: MTL4ArgumentTable
            let paramsBuf: MTLBuffer
            let bridgeEvent: MTLSharedEvent
            var bridgeCounter: UInt64 = 0
            var lastCommitFailed = false

            init?(device: MTLDevice) {
                guard device.supportsFamily(.metal4) else { return nil }
                let qDesc = MTL4CommandQueueDescriptor()
                qDesc.label = "DualScreen.RetinaGPUEncoder.M4"
                // Leave `feedbackQueue` nil so Metal owns its internal serial feedback queue (the SDK header
                // declares `feedbackQueue` as `assign` while the ObjC implementation releases it on teardown).
                let atDesc = MTL4ArgumentTableDescriptor()
                atDesc.label = "DualScreen.RetinaGPUEncoder.Args"
                atDesc.maxBufferBindCount = 14
                atDesc.maxTextureBindCount = 1
                guard let queue = try? device.makeMTL4CommandQueue(descriptor: qDesc),
                      let allocator = device.makeCommandAllocator(),
                      let commandBuffer = device.makeCommandBuffer(),
                      let argTable = try? device.makeArgumentTable(descriptor: atDesc),
                      let paramsBuf = device.makeBuffer(length: max(256, MemoryLayout<FrameParams>.stride),
                                                        options: .storageModeShared),
                      let bridgeEvent = device.makeSharedEvent()
                else { return nil }
                self.queue = queue
                retinaApplyGPUPriority(queue as AnyObject)
                self.allocator = allocator
                self.commandBuffer = commandBuffer
                self.argTable = argTable
                self.paramsBuf = paramsBuf
                self.bridgeEvent = bridgeEvent
            }

            /// Deterministic 64-bit FNV-1a hash of the Metal source for keying the on-disk MTL4Archive binary cache.
            private static func sourceHash(_ text: String) -> String {
                var h: UInt64 = 0xcbf2_9ce4_8422_2325
                for b in text.utf8 {
                    h ^= UInt64(b)
                    h &*= 0x0000_0100_0000_01b3
                }
                return String(format: "%016llx", h)
            }

            private static func archiveURL(device: MTLDevice, source: String) -> URL? {
                guard let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else {
                    return nil
                }
                let cleanName = device.name.map { ($0.isLetter || $0.isNumber) ? $0 : "_" }
                let dir = caches.appendingPathComponent("DualScreen", isDirectory: true)
                return dir.appendingPathComponent("metal4-v1-\(sourceHash(source))-\(String(cleanName)).mtlarc")
            }

            struct KernelSpec {
                let name: String
                let tg: MTLSize
                let simdCoop: Bool
            }

            /// Compiles all compute pipelines via native `MTL4Compiler` + `MTL4ComputePipelineDescriptor` with exact
            /// threadgroup dimensions, macOS 27 `contentionRelief = .none` / `forwardProgressUsage`, and on-disk
            /// `MTL4Archive` binary caching so warm session startups skip shader compilation.
            static func compilePipelines(device: MTLDevice, source: String, specs: [KernelSpec]) -> [String: MTLComputePipelineState]? {
                let url = archiveURL(device: device, source: source)
                let cachedArchive: MTL4Archive? = url.flatMap { try? device.makeArchive(url: $0) }

                let cDesc = MTL4CompilerDescriptor()
                cDesc.label = "DualScreen.RetinaGPUEncoder.M4Compiler"
                var serializer: MTL4PipelineDataSetSerializer?
                if cachedArchive == nil, url != nil {
                    let sDesc = MTL4PipelineDataSetSerializerDescriptor()
                    sDesc.configuration = .captureBinaries
                    if let s = try? device.makePipelineDataSetSerializer(descriptor: sDesc) {
                        cDesc.pipelineDataSetSerializer = s
                        serializer = s
                    }
                }
                guard let compiler = try? device.makeCompiler(descriptor: cDesc) else { return nil }
                let libDesc = MTL4LibraryDescriptor()
                libDesc.source = source
                libDesc.name = "DualScreenRetinaM4"
                guard let library = try? compiler.makeLibrary(descriptor: libDesc) else { return nil }

                var taskOpts: MTL4CompilerTaskOptions?
                if let cachedArchive {
                    let opts = MTL4CompilerTaskOptions()
                    opts.lookupArchives = [cachedArchive]
                    taskOpts = opts
                }

                let pOpts = MTL4PipelineOptions()
                pOpts.shaderValidation = .disabled
                pOpts.shaderReflection = []

                var out = [String: MTLComputePipelineState](minimumCapacity: specs.count)
                for spec in specs {
                    let fnDesc = MTL4LibraryFunctionDescriptor()
                    fnDesc.library = library
                    fnDesc.name = spec.name
                    let pd = MTL4ComputePipelineDescriptor()
                    pd.label = spec.name
                    pd.computeFunctionDescriptor = fnDesc
                    pd.options = pOpts
                    let totalThreads = spec.tg.width * spec.tg.height * spec.tg.depth
                    pd.maxTotalThreadsPerThreadgroup = totalThreads
                    pd.requiredThreadsPerThreadgroup = spec.tg
                    pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = (totalThreads % 32 == 0)
                    if #available(macOS 27.0, *) {
                        // Allow macOS 27's GPU scheduler to grant contention relief to WindowServer and foreground
                        // apps so 60 Hz UI compositing does not drop frames while encoding full-5K movement.
                        pd.contentionRelief = .automatic
                        if spec.simdCoop {
                            pd.forwardProgressUsage = .simdGroupParallel
                        }
                    }
                    guard let pso = try? compiler.makeComputePipelineState(descriptor: pd, compilerTaskOptions: taskOpts) else {
                        return nil
                    }
                    out[spec.name] = pso
                }

                if let serializer, let url {
                    DispatchQueue.global(qos: .utility).async {
                        let fm = FileManager.default
                        let dir = url.deletingLastPathComponent()
                        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
                        let tmp = dir.appendingPathComponent(".tmp-\(UUID().uuidString).mtlarc")
                        if (try? serializer.serializeAsArchiveAndFlush(url: tmp)) != nil {
                            _ = try? fm.replaceItemAt(url, withItemAt: tmp)
                        } else {
                            try? fm.removeItem(at: tmp)
                        }
                    }
                }
                return out
            }
        }
        #endif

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
                atomic_uint dirtyStaticChroma;
                uint reserved;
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
                uint dirtyStaticChroma;
                uint reserved;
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
                uint motionV2Strips[45];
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
                uint dirtyHintLo;
                uint dirtyHintHi;
                uint motionV2;
                uint sustainedLo;
                uint sustainedHi;
                uint exactLo;
                uint exactHi;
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
            // 0. 1-Thread GPU IOSurface Fence Bridge (acquires implicit kernel IOSurface fence on Metal 3
            //    queue and signals MTLSharedEvent for Metal 4 with zero CPU IOSurfaceLock stall!)
            // =========================================================================
            kernel void enc_iosurface_fence_noop(
                texture2d<uint, access::read> cur [[texture(0)]],
                device uint *scratch [[buffer(0)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid == 0u) scratch[0] = cur.read(uint2(0u, 0u)).r;
            }

            kernel void enc_keepalive(
                device uint *scratch [[buffer(0)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid == 0u) scratch[0] = 1u;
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
                bool forced = bit45(params.forceLo, params.forceHi, s);
                if (params.hasPrev != 0u && !forced && !bit45(params.dirtyHintLo, params.dirtyHintHi, s)) return;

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
                bool forced = bit45(params.forceLo, params.forceHi, s);
                if (params.hasPrev != 0u && !forced && !bit45(params.dirtyHintLo, params.dirtyHintHi, s)) return;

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
            // 3. Deterministic 32-bit Row Fingerprint & GPU Exact / Phase Strip Cache Match
            // =========================================================================
            static inline uint enc_row_fp32_tex(texture2d<uint, access::read> cur, uint y) {
                uint h = 0x811C9DC5u;
                for (uint k = 0u; k < 64u; k++) {
                    uint x = k * 80u + ((k * 13u) % 79u);
                    h ^= cur.read(uint2(x, y)).r;
                    h *= 0x9E3779B1u;
                    h ^= h >> 16u;
                }
                h *= 0x85EBCA6Bu;
                h ^= h >> 13u;
                h *= 0xC2B2AE35u;
                return h ^ (h >> 16u);
            }

            kernel void enc_cache_match(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const StripInfoRO *info [[buffer(0)]],
                device const CacheMeta *cacheMeta [[buffer(1)]],
                device const uint4 *cacheStorage [[buffer(2)]],
                device int *reuseSlots [[buffer(3)]],
                constant FrameParams &params [[buffer(4)]],
                device const uint *cacheRowFP [[buffer(5)]],
                device MotionPlan *plans [[buffer(6)]],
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

                threadgroup atomic_uint mismatch;
                uint top = s * ROWS;
                if ((m0 | m1 | m2 | m3) != 0u) {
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
                }
                if (params.motionV2 == 0u) {
                    if (tid == 0u) reuseSlots[s] = -1;
                    return;
                }

                // Tag 11 two-slot vertical phase reuse across cached strips (`rA in 1..<64`).
                threadgroup uint curRowFP[64];
                threadgroup atomic_uint tgHaveALo, tgHaveAHi, tgHaveBLo, tgHaveBHi;
                if (tid < ROWS) curRowFP[tid] = enc_row_fp32_tex(cur, top + tid);
                if (tid == 0u) {
                    atomic_store_explicit(&tgHaveALo, 0u, memory_order_relaxed);
                    atomic_store_explicit(&tgHaveAHi, 0u, memory_order_relaxed);
                    atomic_store_explicit(&tgHaveBLo, 0u, memory_order_relaxed);
                    atomic_store_explicit(&tgHaveBHi, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint myALo = 0u, myAHi = 0u, myBLo = 0u, myBHi = 0u;
                bool slotValid = (tid < params.cacheCount && cacheMeta[tid].valid != 0u);
                if (slotValid) {
                    device const uint *slotFPs = cacheRowFP + tid * ROWS;
                    uint fp0 = curRowFP[0], fpEnd = curRowFP[63];
                    for (uint kA = 1u; kA < ROWS; kA++) {
                        uint rA = ROWS - kA;
                        if (slotFPs[kA] == fp0 && slotFPs[63u] == curRowFP[rA - 1u]) {
                            if (rA < 32u) myALo |= (1u << rA); else myAHi |= (1u << (rA - 32u));
                        }
                        uint kB = ROWS - rA - 1u;
                        if (slotFPs[kB] == fpEnd && slotFPs[0] == curRowFP[rA]) {
                            if (rA < 32u) myBLo |= (1u << rA); else myBHi |= (1u << (rA - 32u));
                        }
                    }
                    if (myALo != 0u) atomic_fetch_or_explicit(&tgHaveALo, myALo, memory_order_relaxed);
                    if (myAHi != 0u) atomic_fetch_or_explicit(&tgHaveAHi, myAHi, memory_order_relaxed);
                    if (myBLo != 0u) atomic_fetch_or_explicit(&tgHaveBLo, myBLo, memory_order_relaxed);
                    if (myBHi != 0u) atomic_fetch_or_explicit(&tgHaveBHi, myBHi, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint pairLo = atomic_load_explicit(&tgHaveALo, memory_order_relaxed)
                            & atomic_load_explicit(&tgHaveBLo, memory_order_relaxed);
                uint pairHi = atomic_load_explicit(&tgHaveAHi, memory_order_relaxed)
                            & atomic_load_explicit(&tgHaveBHi, memory_order_relaxed);
                if ((pairLo | pairHi) == 0u) {
                    if (tid == 0u) reuseSlots[s] = -1;
                    return;
                }

                threadgroup atomic_uint tgMaskB[4];
                threadgroup uint tgSlotAMasks[4];
                for (uint halfIdx = 0u; halfIdx < 2u; halfIdx++) {
                    uint bits = (halfIdx == 0u) ? pairLo : pairHi;
                    while (bits != 0u) {
                        uint rBit = ctz(bits);
                        bits &= bits - 1u;
                        uint rA = halfIdx * 32u + rBit;
                        if (rA < 1u || rA >= ROWS) continue;
                        if (tid < 4u) {
                            atomic_store_explicit(&matchMask[tid], 0u, memory_order_relaxed);
                            atomic_store_explicit(&tgMaskB[tid], 0u, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint maskABit = (rA < 32u) ? (myALo & (1u << rA)) : (myAHi & (1u << (rA - 32u)));
                        if (slotValid && maskABit != 0u) {
                            atomic_fetch_or_explicit(&matchMask[tid >> 5u], 1u << (tid & 31u), memory_order_relaxed);
                        }
                        uint maskBBit = (rA < 32u) ? (myBLo & (1u << rA)) : (myBHi & (1u << (rA - 32u)));
                        if (slotValid && maskBBit != 0u) {
                            atomic_fetch_or_explicit(&tgMaskB[tid >> 5u], 1u << (tid & 31u), memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < 4u) tgSlotAMasks[tid] = atomic_load_explicit(&matchMask[tid], memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        int foundA = -1;
                        for (uint w = 0u; w < 4u && foundA < 0; w++) {
                            uint sBits = tgSlotAMasks[w];
                            while (sBits != 0u) {
                                uint sb = ctz(sBits);
                                sBits &= sBits - 1u;
                                uint slotA = w * 32u + sb;
                                if (tid == 0u) atomic_store_explicit(&mismatch, 0u, memory_order_relaxed);
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                device const uint4 *ptrA = cacheStorage + slotA * STRIP_UINT4S;
                                for (uint row = 0u; row < rA; row++) {
                                    if (atomic_load_explicit(&mismatch, memory_order_relaxed) != 0u) break;
                                    uint y = top + row;
                                    uint rowOff4 = (ROWS - rA + row) * 1280u;
                                    for (uint x4 = tid; x4 < 1280u; x4 += 128u) {
                                        uint x = x4 * 4u;
                                        uint4 c4 = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                                         cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                                        if (any(c4 != ptrA[rowOff4 + x4])) {
                                            atomic_store_explicit(&mismatch, 1u, memory_order_relaxed);
                                            break;
                                        }
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                if (atomic_load_explicit(&mismatch, memory_order_relaxed) == 0u) {
                                    foundA = int(slotA);
                                    break;
                                }
                            }
                        }
                        if (foundA < 0) continue;

                        for (uint w = 0u; w < 4u; w++) {
                            uint sBits = atomic_load_explicit(&tgMaskB[w], memory_order_relaxed);
                            while (sBits != 0u) {
                                uint sb = ctz(sBits);
                                sBits &= sBits - 1u;
                                uint slotB = w * 32u + sb;
                                if (tid == 0u) atomic_store_explicit(&mismatch, 0u, memory_order_relaxed);
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                device const uint4 *ptrB = cacheStorage + slotB * STRIP_UINT4S;
                                for (uint row = rA; row < ROWS; row++) {
                                    if (atomic_load_explicit(&mismatch, memory_order_relaxed) != 0u) break;
                                    uint y = top + row;
                                    uint rowOff4 = (row - rA) * 1280u;
                                    for (uint x4 = tid; x4 < 1280u; x4 += 128u) {
                                        uint x = x4 * 4u;
                                        uint4 c4 = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                                         cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                                        if (any(c4 != ptrB[rowOff4 + x4])) {
                                            atomic_store_explicit(&mismatch, 1u, memory_order_relaxed);
                                            break;
                                        }
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                if (atomic_load_explicit(&mismatch, memory_order_relaxed) == 0u) {
                                    if (tid == 0u) {
                                        reuseSlots[s] = -1;
                                        plans[s] = { int(rA), 0, uint(foundA), slotB, 0u, 0u, 0u, 11u, 0u, 0u, 0u, 0u };
                                    }
                                    return;
                                }
                            }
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

            static inline bool tile_matches_split(
                texture2d<uint, access::read> cur,
                device const uint *shiftSrc,
                device const uint *statSrc,
                uint top, uint col, int ox, int oy, uint splitInfo, uint lane
            ) {
                int xBase = int(col * 128u);
                if (xBase + ox < 0 || xBase + ox + 128 > int(W)) return false;
                bool hasSplit = (splitInfo & 0x80u) != 0u;
                bool topMoves = (splitInfo & 0x40u) != 0u;
                uint splitY = splitInfo & 0x3Fu;
                uint moveStart = !hasSplit ? 0u : (topMoves ? 0u : splitY);
                uint moveEnd = !hasSplit ? ROWS : (topMoves ? splitY : ROWS);
                if (int(top) + int(moveStart) + oy < 0 || int(top) + int(moveEnd) + oy > int(H)) return false;
                uint x = uint(xBase) + lane * 4u;
                uint sx = uint(xBase + ox) + lane * 4u;
                for (uint r = 0u; r < ROWS; r++) {
                    uint y = top + r;
                    bool moveRow = (r >= moveStart && r < moveEnd);
                    uint sy = moveRow ? uint(int(y) + oy) : y;
                    uint basePrev = sy * W + (moveRow ? sx : x);
                    device const uint *refPtr = moveRow ? shiftSrc : statSrc;
                    uint4 c4 = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                     cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                    uint4 p4 = uint4(refPtr[basePrev], refPtr[basePrev + 1u], refPtr[basePrev + 2u], refPtr[basePrev + 3u]);
                    if (simd_any(any(c4 != p4))) return false;
                }
                return true;
            }

            static inline bool tile_use_offset_rows(
                texture2d<uint, access::read> cur,
                device const uint *prev,
                uint top, uint col, int ox, int oy, uint yStart, uint yEnd, bool d8
            ) {
                int left = int(col * 128u);
                if ((ox == 0 && oy == 0) || left + ox < 0 || left + ox + 128 > int(W)) return false;
                if (yEnd <= yStart || int(top) + int(yStart) + oy < 0 || int(top) + int(yEnd) + oy > int(H)) return false;
                int score = 0;
                uint span = yEnd - yStart;
                const uint ys[3] = { yStart + span / 5u, yStart + span / 2u, yStart + (span * 4u) / 5u };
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

            static inline void add_split_cand(threadgroup uint *cands, threadgroup uint &cnt, uint code) {
                for (uint k = 0u; k < cnt; k++) if (cands[k] == code) return;
                if (cnt < 12u) cands[cnt++] = code;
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
                if (plans[s].route == 11u) return;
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
                bool hasHintWhole = (hx != 0 || hy != 0) && (hx != vx || hy != vy)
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
                    if (hasHintWhole && tile_matches_shifted(cur, shiftSrc, top, col, hx, hy, lane)) {
                        if (lane == 0u) {
                            if (col < 32u) atomic_fetch_or_explicit(&hLo, 1u << col, memory_order_relaxed);
                            else atomic_fetch_or_explicit(&hHi, 1u << (col - 32u), memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup int tgOx, tgOy;
                threadgroup uint tgDirtyLo, tgDirtyHi, tgDirtyCnt, tgSplitInfo;
                threadgroup atomic_uint tgMovedLo, tgMovedHi;
                threadgroup uint tgCleanCount, tgCandCnt;
                threadgroup uint tgCands[16];
                threadgroup atomic_uint tgStatRowLo, tgStatRowHi, tgShiftRowLo, tgShiftRowHi;
                if (tid == 0u) {
                    uint svLo = atomic_load_explicit(&vLo, memory_order_relaxed);
                    uint svHi = atomic_load_explicit(&vHi, memory_order_relaxed);
                    uint shLo = atomic_load_explicit(&hLo, memory_order_relaxed);
                    uint shHi = atomic_load_explicit(&hHi, memory_order_relaxed);
                    uint vCnt = popcount(svLo) + popcount(svHi);
                    uint hCnt = popcount(shLo) + popcount(shHi);

                    int ox = vx, oy = vy;
                    uint shiftLo = svLo, shiftHi = svHi;
                    if (hasHintWhole && hCnt > vCnt) {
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
                    tgCleanCount = popcount(cleanLo) + popcount(cleanHi);
                    tgSplitInfo = 0u;
                    atomic_store_explicit(&tgMovedLo, shiftLo, memory_order_relaxed);
                    atomic_store_explicit(&tgMovedHi, shiftHi, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Horizontal split-seam discovery (`Tag 10`, sticky headers/footers) when enabled and dirty tiles remain.
                if (params.motionV2 != 0u && tgDirtyCnt > 0u) {
                    int candX[3] = { tgOx, hx, vx };
                    int candY[3] = { tgOy, hy, vy };
                    for (uint vi = 0u; vi < 3u; vi++) {
                        int cx = candX[vi], cy = candY[vi];
                        if ((cx == 0 && cy == 0) || (cx != 0 && cy != 0) || abs(cx) > 128 || abs(cy) > 128) continue;
                        if (vi >= 1u && cx == candX[0] && cy == candY[0]) continue;
                        if (vi == 2u && cx == candX[1] && cy == candY[1]) continue;
                        uint uLo = info[s].changedTilesLo, uHi = info[s].changedTilesHi & 0xFFu;
                        uint probes[3];
                        uint probeCnt = 0u;
                        if (tid == 0u) {
                            uint allCols[40];
                            uint ac = 0u;
                            for (uint c = 0u; c < TILES; c++) {
                                if (((c < 32u ? uLo : uHi) & (1u << (c & 31u))) != 0u) allCols[ac++] = c;
                            }
                            if (ac > 0u) {
                                if (ac <= 3u) {
                                    for (uint i = 0u; i < ac; i++) tgCands[i] = allCols[i];
                                    tgCandCnt = ac;
                                } else {
                                    tgCands[0] = allCols[0];
                                    tgCands[1] = allCols[ac >> 1u];
                                    tgCands[2] = allCols[ac - 1u];
                                    tgCandCnt = 3u;
                                }
                            } else {
                                tgCandCnt = 0u;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        probeCnt = tgCandCnt;
                        if (probeCnt == 0u) continue;
                        for (uint i = 0u; i < probeCnt; i++) probes[i] = tgCands[i];
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        // Collect unique candidate `splitInfo` codes across up to 3 unmatched probe columns.
                        threadgroup uint tgSplitCands[12];
                        threadgroup uint tgSplitCandCnt;
                        if (tid == 0u) tgSplitCandCnt = 0u;
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint pi = 0u; pi < probeCnt; pi++) {
                            if (tid == 0u) {
                                atomic_store_explicit(&tgStatRowLo, 0u, memory_order_relaxed);
                                atomic_store_explicit(&tgStatRowHi, 0u, memory_order_relaxed);
                                atomic_store_explicit(&tgShiftRowLo, 0u, memory_order_relaxed);
                                atomic_store_explicit(&tgShiftRowHi, 0u, memory_order_relaxed);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid < ROWS) {
                                uint col = probes[pi];
                                uint r = tid;
                                uint y = top + r;
                                int xBase = int(col * 128u);
                                bool fitsX = (xBase + cx >= 0) && (xBase + cx + 128 <= int(W));
                                int sy = int(y) + cy;
                                bool fitsY = (sy >= 0) && (sy < int(H));
                                bool statEq = true;
                                bool shiftEq = fitsX && fitsY;
                                for (uint rx = 0u; rx < 128u; rx += 4u) {
                                    uint x = uint(xBase) + rx;
                                    uint4 c4 = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1u, y)).r,
                                                     cur.read(uint2(x + 2u, y)).r, cur.read(uint2(x + 3u, y)).r);
                                    if (statEq) {
                                        uint b0 = y * W + x;
                                        uint4 s4 = uint4(shiftSrc[b0], shiftSrc[b0 + 1u], shiftSrc[b0 + 2u], shiftSrc[b0 + 3u]);
                                        if (any(c4 != s4)) statEq = false;
                                    }
                                    if (shiftEq) {
                                        uint sx = uint(xBase + cx) + rx;
                                        uint b1 = uint(sy) * W + sx;
                                        uint4 m4 = uint4(shiftSrc[b1], shiftSrc[b1 + 1u], shiftSrc[b1 + 2u], shiftSrc[b1 + 3u]);
                                        if (any(c4 != m4)) shiftEq = false;
                                    }
                                    if (!statEq && !shiftEq) break;
                                }
                                uint bit = 1u << (r & 31u);
                                if (statEq) {
                                    if (r < 32u) atomic_fetch_or_explicit(&tgStatRowLo, bit, memory_order_relaxed);
                                    else atomic_fetch_or_explicit(&tgStatRowHi, bit, memory_order_relaxed);
                                }
                                if (shiftEq) {
                                    if (r < 32u) atomic_fetch_or_explicit(&tgShiftRowLo, bit, memory_order_relaxed);
                                    else atomic_fetch_or_explicit(&tgShiftRowHi, bit, memory_order_relaxed);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid == 0u) {
                                uint stLo = atomic_load_explicit(&tgStatRowLo, memory_order_relaxed);
                                uint stHi = atomic_load_explicit(&tgStatRowHi, memory_order_relaxed);
                                uint shLo = atomic_load_explicit(&tgShiftRowLo, memory_order_relaxed);
                                uint shHi = atomic_load_explicit(&tgShiftRowHi, memory_order_relaxed);
                                uint k = 0u;
                                while (k < ROWS && (((k < 32u ? stLo : stHi) & (1u << (k & 31u))) != 0u)) k++;
                                if (k >= 1u && k < ROWS) add_split_cand(tgSplitCands, tgSplitCandCnt, 0x80u | k);
                                k = ROWS;
                                while (k > 0u && ((((k - 1u) < 32u ? stLo : stHi) & (1u << ((k - 1u) & 31u))) != 0u)) k--;
                                if (k >= 1u && k < ROWS) add_split_cand(tgSplitCands, tgSplitCandCnt, 0xC0u | k);
                                k = 0u;
                                while (k < ROWS && (((k < 32u ? shLo : shHi) & (1u << (k & 31u))) != 0u)) k++;
                                if (k >= 1u && k < ROWS) add_split_cand(tgSplitCands, tgSplitCandCnt, 0xC0u | k);
                                k = ROWS;
                                while (k > 0u && ((((k - 1u) < 32u ? shLo : shHi) & (1u << ((k - 1u) & 31u))) != 0u)) k--;
                                if (k >= 1u && k < ROWS) add_split_cand(tgSplitCands, tgSplitCandCnt, 0x80u | k);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }

                        uint sCnt = tgSplitCandCnt;
                        for (uint si = 0u; si < sCnt; si++) {
                            uint code = tgSplitCands[si];
                            if (tid == 0u) {
                                atomic_store_explicit(&vLo, 0u, memory_order_relaxed);
                                atomic_store_explicit(&vHi, 0u, memory_order_relaxed);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint col = sgId; col < TILES; col += 4u) {
                                if (tile_matches_split(cur, shiftSrc, shiftSrc, top, col, cx, cy, code, lane)) {
                                    if (lane == 0u) {
                                        if (col < 32u) atomic_fetch_or_explicit(&vLo, 1u << col, memory_order_relaxed);
                                        else atomic_fetch_or_explicit(&vHi, 1u << (col - 32u), memory_order_relaxed);
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid == 0u) {
                                uint shLo = atomic_load_explicit(&vLo, memory_order_relaxed);
                                uint shHi = atomic_load_explicit(&vHi, memory_order_relaxed);
                                if ((shLo | shHi) != 0u) {
                                    uint statLo = (~info[s].changedTilesLo) & ~shLo;
                                    uint statHi = ((~info[s].changedTilesHi) & 0xFFu) & ~shHi;
                                    uint cLo = shLo | statLo, cHi = shHi | statHi;
                                    uint cCount = popcount(cLo) + popcount(cHi);
                                    if (cCount > tgCleanCount) {
                                        tgCleanCount = cCount;
                                        tgOx = cx; tgOy = cy;
                                        tgSplitInfo = code;
                                        tgDirtyLo = ~cLo;
                                        tgDirtyHi = (~cHi) & 0xFFu;
                                        tgDirtyCnt = TILES - cCount;
                                        atomic_store_explicit(&tgMovedLo, shLo, memory_order_relaxed);
                                        atomic_store_explicit(&tgMovedHi, shHi, memory_order_relaxed);
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }

                int ox = tgOx, oy = tgOy;
                uint splitCode = tgSplitInfo;
                bool hasSplit = (splitCode & 0x80u) != 0u;
                uint splitY = splitCode & 0x3Fu;
                uint yStart = !hasSplit ? 0u : ((splitCode & 0x40u) != 0u ? 0u : splitY);
                uint yEnd = !hasSplit ? ROWS : ((splitCode & 0x40u) != 0u ? splitY : ROWS);
                if ((ox != 0 || oy != 0) && tid < TILES) {
                    uint col = tid;
                    uint bit = 1u << (col & 31u);
                    bool isDirty = ((col < 32u ? tgDirtyLo : tgDirtyHi) & bit) != 0u;
                    bool voteShift = hasSplit
                        ? tile_use_offset_rows(cur, prev, top, col, ox, oy, yStart, yEnd, params.depth8 != 0u)
                        : tile_use_offset(cur, prev, top, col, ox, oy, params.depth8 != 0u);
                    if (isDirty && voteShift) {
                        if (col < 32u) atomic_fetch_or_explicit(&tgMovedLo, bit, memory_order_relaxed);
                        else atomic_fetch_or_explicit(&tgMovedHi, bit, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    uint movedLo = atomic_load_explicit(&tgMovedLo, memory_order_relaxed);
                    uint movedHi = atomic_load_explicit(&tgMovedHi, memory_order_relaxed);
                    if (movedLo == 0u && movedHi == 0u) { ox = 0; oy = 0; splitCode = 0u; }
                    plans[s] = { ox, oy, movedLo, movedHi, tgDirtyLo, tgDirtyHi, tgDirtyCnt, 0u, 0u, splitCode, 0u, 0u };
                }
            }

            // =========================================================================
            // 7A. Build compact strip list & indirect dispatch args for Smart Text Classifier
            // =========================================================================
            // A video in a small window: 4..12 dirty tiles and no tile that is an exact copy of the frame before at
            // the strip's offset (`copied`, a page that scrolls). Until 0.7.25 this asked for no offset at all, and
            // a pan inside the video (dirty tiles that the offset predicts better) sent the strip down the lossless
            // motion route: a 960 x 540 video cost 1.2 MB a frame and a quarter of a core.
            static inline bool is_small_stationary_video_ro(device const MotionPlan *plans, constant FrameParams &params, uint s,
                                                            uint changedTilesLo, uint changedTilesHi) {
                uint copied = ((plans[s].movedLo & ~plans[s].dirtyLo) & changedTilesLo)
                            | ((plans[s].movedHi & ~plans[s].dirtyHi) & changedTilesHi);
                return params.chromaEnabled != 0u && params.chromaTiles != 0u && params.qualityMode != 0u
                    && !bit45(params.forceLo, params.forceHi, s)
                    && copied == 0u && plans[s].dirtyCount >= 4u && plans[s].dirtyCount <= 12u;
            }

            static inline bool needs_text_check_ro(device const StripInfoRO *info, device const int *reuseSlots,
                                                   device const MotionPlan *plans, constant FrameParams &params, uint s) {
                return info[s].changed != 0u
                    && reuseSlots[s] < 0
                    && plans[s].route != 11u
                    && (params.hasPrev == 0u || params.motionCopies == 0u || plans[s].dirtyCount > 12u
                        || is_small_stationary_video_ro(plans, params, s, info[s].changedTilesLo, info[s].changedTilesHi));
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
                        || is_small_stationary_video_ro(plans, params, s,
                               atomic_load_explicit(&info[s].changedTilesLo, memory_order_relaxed),
                               atomic_load_explicit(&info[s].changedTilesHi, memory_order_relaxed)));
            }

            // Once a strip has a confirmed narrow stroke, the full-strip rule already selects lossless.
            // Tile-masked routes still need per-tile statistics. Previously chroma strips are typically video.
            static inline bool needs_more_text_samples(device StripInfo *info, device const MotionPlan *plans,
                                                      constant FrameParams &params, uint s, uint lane) {
                if (bit45(params.prevChromaLo, params.prevChromaHi, s) || plans[s].dirtyCount <= 35u) return true;
                uint found = 0u;
                if (lane == 0u) found = atomic_load_explicit(&info[s].hasNarrowStrokes, memory_order_relaxed);
                return simd_broadcast_first(found) == 0u;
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
                checkS = checkS && needs_more_text_samples(info, plans, params, s, lane);
                checkN = checkN && needs_more_text_samples(info, plans, params, neighbor, lane);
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
                uint dCrispY = 0u, dSharpC = 0u, dStaticC = 0u;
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
                    if (isSharpC && allUn) dStaticC++;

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
                uint sDStatic = simd_sum(dStaticC);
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
                            if (sDStatic) atomic_fetch_add_explicit(&info[s].dirtyStaticChroma, sDStatic, memory_order_relaxed);
                        }
                        if (sNarrow >= 5u) {
                            atomic_store_explicit(&info[s].hasNarrowStrokes, 1u, memory_order_relaxed);
                            if (tileDirty) {
                                atomic_fetch_add_explicit(&info[s].dirtyHasNarrowStrokes, 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if (checkN && sNarrow >= 5u) {
                        atomic_store_explicit(&info[neighbor].hasNarrowStrokes, 1u, memory_order_relaxed);
                        if (bit40(plans[neighbor].dirtyLo, plans[neighbor].dirtyHi, col)) {
                            atomic_fetch_add_explicit(&info[neighbor].dirtyHasNarrowStrokes, 1u, memory_order_relaxed);
                        }
                    }
                }
            }

            // Whether the dirty tiles of strip `s` hold text or UI, which stays lossless.
            // A single frame cannot tell a film from a page: anything with a flat quarter and one crisp edge, sixteen
            // crisp edges, twelve sharp chroma edges or one row of thin strokes counts as text. A video scaled down
            // into a window has all of those (blades of grass, an outline against the sky), so every strip of a
            // 960 x 540 video went out lossless: 1.2 MB a frame and a quarter of a core.
            // A strip that has changed like a video for half a second (`sustained`: four or more dirty tiles, none of
            // them copied by a scroll, frame after frame) is judged by density instead. Measured per strip of seven
            // tiles on text of 22 to 32 px over flat pages, wallpaper, blurred and unblurred video (rules.py): text has
            // 53 or more crisp edges, video at most 43; thin-stroke rows 0 to 105 against 0 to 8; flat pages are 78%
            // flat or more, video at most 58%. Coloured UI at rest inside the dirty tiles (a link, an icon beside
            // the player) is text whatever moves next to it. Luma is native in every route, and whatever comes
            // to rest is sent once more, lossless (`RetinaEncoder.encode(atRest:)`).
            static inline bool dirty_text_or_ui(device const StripInfoRO *info, constant FrameParams &params, uint s, uint dirtyCnt) {
                if (bit45(params.sustainedLo, params.sustainedHi, s)) {
                    return (info[s].dirtyFlatCount >= dirtyCnt * 3275u)
                        || (info[s].dirtyCrispYCount >= dirtyCnt * 8u)
                        || (info[s].dirtyHasNarrowStrokes >= dirtyCnt * 2u)
                        || (info[s].dirtyStaticChroma >= 4u);
                }
                return (info[s].dirtyFlatCount >= dirtyCnt * 3275u)
                    || (info[s].dirtyFlatCount >= dirtyCnt * 1025u
                        && (info[s].dirtyCrispYCount > 0u || info[s].dirtySharpFlatChroma > 0u))
                    || (info[s].dirtyCrispYCount >= 16u)
                    || (info[s].dirtySharpFlatChroma >= 12u)
                    || (info[s].dirtyHasNarrowStrokes != 0u);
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
                uint motionCnt = 0u, motionV2Cnt = 0u, refCopyCnt = 0u, rankCnt = 0u, photoCnt = 0u, chromaCnt = 0u, compactCnt = 0u;
                uint maxChromaBlocks = 0u, maxMotionV2Blocks = 0u;

                for (uint s = 0u; s < STRIPS; s++) {
                    compactSizes[s] = 0u;
                    bool isChanged = (info[s].changed != 0u);
                    bool isCarry = (!isChanged && params.hasPrev != 0u && bit45(params.lastMaskLo, params.lastMaskHi, s));
                    if (isChanged || isCarry) {
                        lists->refCopyStrips[refCopyCnt++] = s;
                    }
                    if (!isChanged) {
                        plans[s].route = 0u;
                        continue;
                    }
                    if (reuseSlots[s] >= 0) {
                        plans[s].route = 0u;
                        if (params.motionV2 != 0u) lists->compactStrips[compactCnt++] = s;
                        continue;
                    }
                    if (plans[s].route == 11u) {
                        lists->compactStrips[compactCnt++] = s;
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

                    // Small/medium video windows (4..12 dirty tiles = 512..1536 px wide, no tile copied by a scroll):
                    // prefer 100%-GPU Tile-Masked Tag 9 over CPU LZ4 whenever dirty tiles have no crisp text/UI!
                    // Scrolling (a copied tile), typing/cursor (dirtyCnt < 4), and text/UI still take lossless route 1.
                    if (is_small_stationary_video_ro(plans, params, s, info[s].changedTilesLo, info[s].changedTilesHi)
                        && params.hasPrev != 0u && params.motionCopies != 0u) {
                        bool dirtyIsTextOrUI = dirty_text_or_ui(info, params, s, dirtyCnt);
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
                        if (params.motionV2 != 0u) {
                            uint nb = dirtyCnt * 4u;
                            plans[s].route = 10u;
                            if (nb > 0u) {
                                lists->motionV2Strips[motionV2Cnt++] = s;
                                if (nb > maxMotionV2Blocks) maxMotionV2Blocks = nb;
                            }
                            lists->compactStrips[compactCnt++] = s;
                            continue;
                        }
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
                        bool dirtyIsTextOrUI = dirty_text_or_ui(info, params, s, dirtyCnt);
                        if (!protectsText || !dirtyIsTextOrUI) {
                            plans[s].route = want420 ? 9u : 8u;
                            lists->chromaStrips[chromaCnt++] = s;
                            lists->compactStrips[compactCnt++] = s;
                            uint nb = want420 ? (dirtyCnt + ((dirtyCnt + 1u) >> 1u)) : (2u * dirtyCnt);
                            if (nb > maxChromaBlocks) maxChromaBlocks = nb;
                            continue;
                        }
                    }

                    // A strip at rest that the display holds as chroma goes out exact (`exactLo`): it is forced, so
                    // neither tile rule above took it.
                    bool wantChroma = (params.chromaEnabled != 0u && params.qualityMode != 0u)
                                      && (!protectsText || !isTextOrUI)
                                      && !bit45(params.exactLo, params.exactHi, s);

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

                // Full 4:2:0 strips update both references in the chroma preparation pass.
                // Omit these strips from the separate reference update.
                if (chromaCnt != 0u && (params.qualityMode == 2u || params.qualityMode == 4u)) {
                    uint keep = 0u;
                    for (uint j = 0u; j < refCopyCnt; ++j) {
                        uint strip = lists->refCopyStrips[j];
                        if (plans[strip].route != 6u) lists->refCopyStrips[keep++] = strip;
                    }
                    refCopyCnt = keep;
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
                indArgs[9] = { maxMotionV2Blocks, motionV2Cnt, motionV2Cnt > 0u ? 1u : 0u, 0u };
            }

            // =========================================================================
            // 9B. Indirect Tag 10 Motion V2 Bit-Plane Block Coder (`code_planes_tg`)
            // =========================================================================
            kernel void enc_motion_v2_blocks(
                texture2d<uint, access::read> cur [[texture(0)]],
                device const uint *prev [[buffer(0)]],
                device const MotionPlan *plans [[buffer(1)]],
                device const DispatchLists *lists [[buffer(2)]],
                device uchar *blockOut [[buffer(3)]],
                device uint *blockSizes [[buffer(4)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint sgId [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                uint b = tgid.x;
                uint s = lists->motionV2Strips[tgid.y];
                MotionPlan p = plans[s];
                uint t = b >> 2u;
                if (t >= p.dirtyCount) return;
                uint q = b & 3u;
                uint col = nth_set_bit(p.dirtyLo, p.dirtyHi, t);
                uint bit = 1u << (col & 31u);
                bool shift = ((col < 32u ? p.movedLo : p.movedHi) & bit) != 0u;
                uint splitInfo = p.pad0;
                bool hasSplit = (splitInfo & 0x80u) != 0u;
                bool topMoves = (splitInfo & 0x40u) != 0u;
                uint splitY = splitInfo & 0x3Fu;
                uint top = s * ROWS;
                uint xBase = col * 128u;

                threadgroup uint planes[32][64];
                threadgroup uint planeSizes[32];
                threadgroup uint planeGMasks[32];
                threadgroup uint planeRaw[32];
                threadgroup uint planeOffsets[32];

                for (uint iter = 0u; iter < 8u; iter++) {
                    uint g = iter * 8u + sgId;
                    uint localIdx = g * 32u + lane;
                    uint row = q * 16u + (localIdx >> 7u);
                    uint lx = localIdx & 127u;
                    uint x = xBase + lx;
                    uint y = top + row;
                    bool moveRow = !hasSplit || (topMoves ? (row < splitY) : (row >= splitY));
                    bool useShift = shift && moveRow;
                    uint sx = uint(int(x) + (useShift ? p.dx : 0));
                    uint sy = uint(int(y) + (useShift ? p.dy : 0));
                    uint cw = cur.read(uint2(x, y)).r;
                    uint pw = prev[sy * W + sx];
                    uint r = zig8(sub8(cw, pw));
                    uint orAll = simd_or(r);
                    planes[lane][g] = 0u;
                    uint m = orAll;
                    while (m != 0u) {
                        uint bitIdx = ctz(m);
                        m &= m - 1u;
                        uint wPlane = uint(static_cast<simd_vote::vote_t>(simd_ballot((r & (1u << bitIdx)) != 0u)));
                        if (lane == 0u) planes[bitIdx][g] = wPlane;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint bIdx = s * MAX_BLOCKS + b;
                code_planes_tg(planes, planeSizes, planeGMasks, planeRaw, planeOffsets,
                               blockOut + bIdx * BLOCK_STRIDE, blockSizes + bIdx, sgId, lane);
            }

            // =========================================================================
            // 9. Indirect Motion Dirty-Tile Residual Pack (40 x motionCnt TGs, 128-bit vec4 read)
            // =========================================================================
            kernel void enc_motion_pack(
                texture2d<uint, access::read> cur4 [[texture(0)]],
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
                uint x4 = col * 32u + tid2.x;
                uint sx = uint(int(x) + ox);
                for (uint r = tid2.y; r < ROWS; r += 4u) {
                    uint y = top + r;
                    uint sy = uint(int(y) + oy);
                    uint prevIdx = sy * W + sx;
                    uint outIdx = outTileBase + r * 128u + lx;
                    uint4 c4 = cur4.read(uint2(x4, y));
                    dirtyResiduals[outIdx + 0u] = c4.x - prev[prevIdx + 0u];
                    dirtyResiduals[outIdx + 1u] = c4.y - prev[prevIdx + 1u];
                    dirtyResiduals[outIdx + 2u] = c4.z - prev[prevIdx + 2u];
                    dirtyResiduals[outIdx + 3u] = c4.w - prev[prevIdx + 3u];
                }
            }

            // =========================================================================
            // 10. Indirect Reference Update (only touched strips: 40 x refCopyCnt*16 TGs, 128-bit vec4 read!)
            // =========================================================================
            kernel void enc_ref_copy(
                texture2d<uint, access::read> cur4 [[texture(0)]],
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
                    if (route == 11u) {
                        uint rA = uint(plans[s].dx);
                        uint4 rc = (localRow < rA)
                            ? cacheStorage[plans[s].movedLo * STRIP_UINT4S + (ROWS - rA + localRow) * 1280u + gx]
                            : cacheStorage[plans[s].movedHi * STRIP_UINT4S + (localRow - rA) * 1280u + gx];
                        next[idx4] = rc;
                        if (params.writeRawPrev != 0u) rawPrev[idx4] = rc;
                        return;
                    }
                    // The 4:2:0 prep owns raw + reconstructed bytes for updated tiles.
                    if (route == 9u && bit40(plans[s].dirtyLo, plans[s].dirtyHi, tgid.x)) return;
                    uint4 c4 = cur4.read(uint2(gx, y));
                    if (route == 1u || route == 10u) {
                        uint col = tgid.x;
                        bool isDirty = bit40(plans[s].dirtyLo, plans[s].dirtyHi, col);
                        bool isMoved = bit40(plans[s].movedLo, plans[s].movedHi, col);
                        uint splitInfo = plans[s].pad0;
                        bool hasSplit = (route == 10u) && ((splitInfo & 0x80u) != 0u);
                        bool moveRow = !hasSplit || (((splitInfo & 0x40u) != 0u)
                            ? (localRow < (splitInfo & 0x3Fu))
                            : (localRow >= (splitInfo & 0x3Fu)));
                        if (isDirty) {
                            next[idx4] = c4;
                        } else if (isMoved && moveRow) {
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
            // 11. Indirect GPU Rank Table Builder (check-before-atomic, 128-bit vec4 read)
            // =========================================================================
            kernel void enc_photo_rank_hist(
                texture2d<uint, access::read> cur4 [[texture(0)]],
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
                    for (uint x4 = tid; x4 < 1280u; x4 += 256u) {
                        uint4 px = cur4.read(uint2(x4, y));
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
            // 14A. Indirect Single-Read YCoCg 4:2:0 Prep (40 x chromaCnt*8 TGs, 128-bit vec4 read!)
            // =========================================================================
            kernel void enc_ycocg420_prep(
                texture2d<uint, access::read> cur4 [[texture(0)]],
                device const MotionPlan *plans [[buffer(0)]],
                device const DispatchLists *lists [[buffer(1)]],
                device uint *ycocgOut [[buffer(2)]],
                device uint4 *refsNext4 [[buffer(3)]],
                constant FrameParams &params [[buffer(4)]],
                device uint4 *rawPrev4 [[buffer(5)]],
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
                uint4 top4 = cur4.read(uint2(xWord, yTop));
                uint4 bot4 = cur4.read(uint2(xWord, yTop + 1u));
                if (params.writeRawPrev != 0u) {
                    rawPrev4[yTop * 1280u + xWord] = top4;
                    rawPrev4[(yTop + 1u) * 1280u + xWord] = bot4;
                }
                int r00, g00, b00, r01, g01, b01, r02, g02, b02, r03, g03, b03;
                int r10, g10, b10, r11, g11, b11, r12, g12, b12, r13, g13, b13;
                extract_rgb8(top4.x, d8, r00, g00, b00);
                extract_rgb8(top4.y, d8, r01, g01, b01);
                extract_rgb8(top4.z, d8, r02, g02, b02);
                extract_rgb8(top4.w, d8, r03, g03, b03);
                extract_rgb8(bot4.x, d8, r10, g10, b10);
                extract_rgb8(bot4.y, d8, r11, g11, b11);
                extract_rgb8(bot4.z, d8, r12, g12, b12);
                extract_rgb8(bot4.w, d8, r13, g13, b13);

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

            // Transpose 32 residual words into bitplanes. Each step swaps one bit of the lane
            // index with the corresponding bit of the word index. Lane p ends with plane p.
            template <uint stride, uint lowMask>
            static inline uint transpose_plane_step(uint word, uint lane) {
                uint peer = simd_shuffle_xor(word, stride);
                if ((lane & stride) != 0u) return (word & ~lowMask) | ((peer >> stride) & lowMask);
                return (word & lowMask) | ((peer & lowMask) << stride);
            }

            static inline uint transpose_plane_word(uint word, uint lane) {
                word = transpose_plane_step<1u,  0x55555555u>(word, lane);
                word = transpose_plane_step<2u,  0x33333333u>(word, lane);
                word = transpose_plane_step<4u,  0x0f0f0f0fu>(word, lane);
                word = transpose_plane_step<8u,  0x00ff00ffu>(word, lane);
                return transpose_plane_step<16u, 0x0000ffffu>(word, lane);
            }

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
                    planes[lane][g] = transpose_plane_word(r, lane);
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
                device const int *reuseSlots [[buffer(9)]],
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
                    int rSlot = reuseSlots[s];
                    if (rSlot >= 0) {
                        uint sl = uint(rSlot);
                        dst[0] = 5u;
                        dst[1] = uchar((sl >> 8u) & 0xFFu);
                        dst[2] = uchar(sl & 0xFFu);
                        numBlocks = 0u;
                        totalSize = 3u;
                        compactSizes[s] = 3u;
                    } else if (route == 11u) {
                        uint rA = uint(p.dx);
                        uint sA = p.movedLo, sB = p.movedHi;
                        dst[0] = 11u;
                        dst[1] = uchar(rA & 0xFFu);
                        dst[2] = uchar((sA >> 8u) & 0xFFu); dst[3] = uchar(sA & 0xFFu);
                        dst[4] = uchar((sB >> 8u) & 0xFFu); dst[5] = uchar(sB & 0xFFu);
                        numBlocks = 0u;
                        totalSize = 6u;
                        compactSizes[s] = 6u;
                    } else if (route == 10u) {
                        uint nb = p.dirtyCount * 4u;
                        numBlocks = nb;
                        uint at = 24u;
                        bool overflow = false;
                        for (uint bi = 0u; bi < nb; bi++) {
                            uint sz = blockSizes[s * MAX_BLOCKS + bi];
                            if (sz == 0u || sz > 8200u) { overflow = true; break; }
                            bOff[bi] = at;
                            bLen[bi] = sz;
                            at += sz;
                            if (at >= STRIP_BYTES - 4u) { overflow = true; break; }
                        }
                        if (overflow) {
                            totalSize = 0u;
                            compactSizes[s] = 0u;
                        } else {
                            uint dxU = uint(p.dx), dyU = uint(p.dy);
                            dst[0] = 10u;
                            dst[1] = uchar(p.pad0 & 0xFFu);
                            dst[2] = uchar((dxU >> 8u) & 0xFFu); dst[3] = uchar(dxU & 0xFFu);
                            dst[4] = uchar((dyU >> 8u) & 0xFFu); dst[5] = uchar(dyU & 0xFFu);
                            dst[6] = uchar((p.movedHi >> 24u) & 0xFFu); dst[7] = uchar((p.movedHi >> 16u) & 0xFFu);
                            dst[8] = uchar((p.movedHi >> 8u) & 0xFFu);  dst[9] = uchar(p.movedHi & 0xFFu);
                            dst[10] = uchar((p.movedLo >> 24u) & 0xFFu); dst[11] = uchar((p.movedLo >> 16u) & 0xFFu);
                            dst[12] = uchar((p.movedLo >> 8u) & 0xFFu);  dst[13] = uchar(p.movedLo & 0xFFu);
                            dst[14] = uchar((p.dirtyHi >> 24u) & 0xFFu); dst[15] = uchar((p.dirtyHi >> 16u) & 0xFFu);
                            dst[16] = uchar((p.dirtyHi >> 8u) & 0xFFu);  dst[17] = uchar(p.dirtyHi & 0xFFu);
                            dst[18] = uchar((p.dirtyLo >> 24u) & 0xFFu); dst[19] = uchar((p.dirtyLo >> 16u) & 0xFFu);
                            dst[20] = uchar((p.dirtyLo >> 8u) & 0xFFu);  dst[21] = uchar(p.dirtyLo & 0xFFu);
                            dst[22] = uchar((nb >> 8u) & 0xFFu); dst[23] = uchar(nb & 0xFFu);
                            totalSize = at;
                            compactSizes[s] = at;
                        }
                    } else if (route == 8u || route == 9u) {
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
                uint nb = numBlocks;
                if (tot == 0u || nb == 0u) return;

                device uchar *dst = compactOut + s * STRIP_BYTES;
                if (route == 4u && rankOk[s] != 0u && tid < 96u) {
                    uint w = rankHist[s * 96u + tid];
                    uint off = 132u + tid * 4u;
                    *reinterpret_cast<device packed_uchar4 *>(dst + off) = packed_uchar4(
                        uchar(w & 0xFFu), uchar((w >> 8u) & 0xFFu),
                        uchar((w >> 16u) & 0xFFu), uchar((w >> 24u) & 0xFFu));
                }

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
                    bool isGPU = (sz > 0u) && (reuseSlots[s] >= 0 || route == 11u || route == 10u
                                               || (route >= 2u && route <= 9u && route != 7u));
                    bool eligibleStash = bit45(params.eligibleStashLo, params.eligibleStashHi, s);
                    if (!isGPU || (reuseSlots[s] >= 0 && params.motionV2 == 0u) || eligibleStash) {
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
                if (canPack && changedCnt > 0u && (params.motionV2 != 0u || cursor >= 65536u)) {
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

        init?(preferMetal4: Bool? = nil) {
            guard F.width == 5120, F.height == 2880, F.rows == 64, F.count == 45, F.pitch == 5120 * 4,
                  let device = MTLCreateSystemDefaultDevice(), device.hasUnifiedMemory,
                  let queue = device.makeCommandQueue()
            else { return nil }

            let envNoM4 = ProcessInfo.processInfo.environment["NO_METAL4"] != nil
            let prefM4 = UserDefaults.standard.object(forKey: "retina.metal4") as? Bool ?? true
            let wantM4 = preferMetal4 ?? (!envNoM4 && prefM4)

            var compiledM4: [String: MTLComputePipelineState]?
            var m4Candidate: AnyObject?
            #if compiler(>=6.2)
            if wantM4, #available(macOS 26.0, *), let m4 = Metal4State(device: device) {
                let specs: [Metal4State.KernelSpec] = [
                    .init(name: "enc_iosurface_fence_noop", tg: MTLSize(width: 1, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_keepalive",            tg: MTLSize(width: 1, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_diff_tiles",           tg: MTLSize(width: 32, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_diff_tiles_vec4",      tg: MTLSize(width: 32, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_fingerprint",          tg: MTLSize(width: 32, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_cache_match",          tg: MTLSize(width: 128, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_motion_search",        tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_motion_hint",          tg: MTLSize(width: 1, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_motion_eval",          tg: MTLSize(width: 128, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_classify_plan",        tg: MTLSize(width: 1, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_classify_changed",     tg: MTLSize(width: 32, height: 4, depth: 1), simdCoop: false),
                    .init(name: "enc_route_strips",         tg: MTLSize(width: 1, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_motion_pack",          tg: MTLSize(width: 32, height: 4, depth: 1), simdCoop: false),
                    .init(name: "enc_ref_copy",             tg: MTLSize(width: 32, height: 4, depth: 1), simdCoop: false),
                    .init(name: "enc_photo_rank_hist",      tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_photo_encode_blocks",  tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_ycocg422_prep",        tg: MTLSize(width: 32, height: 4, depth: 1), simdCoop: false),
                    .init(name: "enc_chroma422_blocks",     tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_ycocg420_prep",        tg: MTLSize(width: 32, height: 4, depth: 1), simdCoop: false),
                    .init(name: "enc_chroma420_blocks",     tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_compact_strips",       tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_pack_wire_plan",       tg: MTLSize(width: 1, height: 1, depth: 1), simdCoop: false),
                    .init(name: "enc_pack_wire_auto",       tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: true),
                    .init(name: "enc_motion_v2_blocks",     tg: MTLSize(width: 256, height: 1, depth: 1), simdCoop: true),
                ]
                if let psos = Metal4State.compilePipelines(device: device, source: Self.metalSource, specs: specs) {
                    compiledM4 = psos
                    m4Candidate = m4
                }
            }
            #endif

            let fallbackLib: MTLLibrary? = (compiledM4 == nil)
                ? (try? device.makeLibrary(source: Self.metalSource, options: nil)) : nil
            func pso(_ name: String) -> MTLComputePipelineState? {
                if let p = compiledM4?[name] { return p }
                return fallbackLib?.makeFunction(name: name).flatMap { try? device.makeComputePipelineState(function: $0) }
            }
            guard let iosurfaceFencePSO = pso("enc_iosurface_fence_noop"),
                  let keepalivePSO = pso("enc_keepalive"),
                  let diffTilesPSO = pso("enc_diff_tiles"),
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
                  chroma420PSO.threadExecutionWidth == 32,
                  let compactPSO = pso("enc_compact_strips"),
                  let packWirePlanPSO = pso("enc_pack_wire_plan"),
                  let packWireAutoPSO = pso("enc_pack_wire_auto"),
                  let motionV2BlocksPSO = pso("enc_motion_v2_blocks")
            else { return nil }

            func shared(_ bytes: Int) -> MTLBuffer? {
                device.makeBuffer(length: max(256, bytes), options: .storageModeShared)
            }
            guard let stripInfoBuf = shared(F.count * MemoryLayout<StripInfo>.stride),
                  let cacheMetaBuf = shared(Self.maxCacheSlots * MemoryLayout<CacheMeta>.stride),
                  let cacheRowFPBuf = shared(Self.maxCacheSlots * F.rows * 4),
                  let reuseSlotsBuf = shared(F.count * 4),
                  let skipMotionBuf = shared(F.count * 4),
                  let votesBuf = shared(F.count * MemoryLayout<MotionVote>.stride),
                  let hintBuf = shared(MemoryLayout<MotionHint>.stride),
                  let plansBuf = shared(F.count * MemoryLayout<MotionPlanGPU>.stride),
                  let indirectArgsBuf = shared(16 * 16),
                  let dispatchListsBuf = shared(8 * F.count * 4),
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
            retinaApplyGPUPriority(queue as AnyObject)
            self.iosurfaceFencePSO = iosurfaceFencePSO
            self.keepalivePSO = keepalivePSO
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
            self.motionV2BlocksPSO = motionV2BlocksPSO
            self.cacheRowFPBuf = cacheRowFPBuf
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

            if #available(macOS 15.0, *), let residency = ResidencyTracker(device: device) {
                let persistent: [MTLBuffer] = [
                    stripInfoBuf, cacheMetaBuf, cacheRowFPBuf, reuseSlotsBuf, skipMotionBuf, votesBuf, hintBuf, plansBuf,
                    indirectArgsBuf, dispatchListsBuf, dirtyResBuf, rankHistBuf, rankMapBuf, rankOkBuf,
                    ycocgBuf, blockOutBuf, blockSizesBuf, compactOutBuf, compactSizesBuf, wirePlanBuf, dummyBuf
                ]
                for b in persistent { residency.add(b) }
                var attachedToM4 = false
                #if compiler(>=6.2)
                if #available(macOS 26.0, *), let m4 = m4Candidate as? Metal4State {
                    residency.add(m4.paramsBuf)
                    residency.attach(to: m4.queue)
                    self.metal4Storage = m4
                    attachedToM4 = true
                }
                #endif
                if !attachedToM4 {
                    residency.attach(to: queue)
                }
                self.residencyStorage = residency
            }
        }

        deinit {
            if #available(macOS 15.0, *) {
                for bound in textures.values { ResidencyTracker.releaseOneShot(bound.residencySet) }
                for w in boundWireBuffers { ResidencyTracker.releaseOneShot(w.residencySet) }
                if let residency = residencyStorage as? ResidencyTracker {
                    #if compiler(>=6.2)
                    if #available(macOS 26.0, *), let m4 = metal4Storage as? Metal4State {
                        residency.detach(from: m4.queue)
                        return
                    }
                    #endif
                    residency.detach(from: queue)
                }
            }
        }

        private func trackResource(_ resource: MTLResource) {
            if #available(macOS 15.0, *), let r = residencyStorage as? ResidencyTracker {
                r.add(resource)
            }
        }

        private func untrackResource(_ resource: MTLResource) {
            if #available(macOS 15.0, *), let r = residencyStorage as? ResidencyTracker {
                r.remove(resource)
            }
        }

        private func commitResidencyIfNeeded() {
            if #available(macOS 15.0, *), let r = residencyStorage as? ResidencyTracker {
                r.commitIfNeeded()
            }
        }

        private func wireResidencySet(for buffer: MTLBuffer) -> AnyObject? {
            if let existing = boundWireBuffers.first(where: { $0.buffer === buffer }) {
                return existing.residencySet
            }
            var rs: AnyObject?
            if #available(macOS 15.0, *) {
                rs = ResidencyTracker.makeOneShot(device: device, label: "DualScreen.WireSlab", allocations: [buffer])
            }
            boundWireBuffers.append(BoundWire(buffer: buffer, residencySet: rs))
            while boundWireBuffers.count > 4 {
                let oldest = boundWireBuffers.removeFirst()
                if #available(macOS 15.0, *) { ResidencyTracker.releaseOneShot(oldest.residencySet) }
            }
            return rs
        }

        private func refBuffer(_ ptr: UnsafeMutableRawPointer) -> MTLBuffer? {
            if let b = refBuffers[ptr] { return b }
            guard let b = device.makeBuffer(bytesNoCopy: ptr, length: F.stripBytes * F.count,
                                            options: .storageModeShared, deallocator: nil)
            else { return nil }
            refBuffers[ptr] = b
            trackResource(b)
            return b
        }

        private func cacheBuffer(_ cache: HostStripCache?) -> MTLBuffer? {
            guard let cache, cache.count <= Self.maxCacheSlots else { return nil }
            if cacheBufferPtr == cache.rawStorage, let existing = cacheStorageBuf { return existing }
            guard let b = device.makeBuffer(bytesNoCopy: cache.rawStorage, length: cache.storageBytes,
                                            options: .storageModeShared, deallocator: nil)
            else { return nil }
            if let old = cacheStorageBuf { untrackResource(old) }
            cacheBufferPtr = cache.rawStorage
            cacheStorageBuf = b
            trackResource(b)
            syncedCacheVersion = .max
            return b
        }

        func clearTextures() {
            if #available(macOS 15.0, *) {
                for bound in textures.values { ResidencyTracker.releaseOneShot(bound.residencySet) }
            }
            textures.removeAll()
        }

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
            let d4 = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Uint, width: F.width / 4, height: F.height,
                                                              mipmapped: false)
            d4.usage = [.shaderRead]
            d4.storageMode = .shared
            guard let t = device.makeTexture(descriptor: d, iosurface: surface, plane: 0),
                  let t4 = device.makeTexture(descriptor: d4, iosurface: surface, plane: 0)
            else { return nil }
            var rs: AnyObject?
            if #available(macOS 15.0, *) {
                rs = ResidencyTracker.makeOneShot(device: device, label: "DualScreen.IOSurface", allocations: [t, t4])
            }
            let bound = BoundTex(texture: t, texture4: t4, residencySet: rs, lastRun: runs)
            if id != 0 {
                let stale = textures.filter { runs - $0.value.lastRun > 3600 }
                for (k, v) in stale {
                    if #available(macOS 15.0, *) { ResidencyTracker.releaseOneShot(v.residencySet) }
                    textures.removeValue(forKey: k)
                }
                while textures.count >= 24, let oldest = textures.min(by: { $0.value.lastRun < $1.value.lastRun }) {
                    if #available(macOS 15.0, *) { ResidencyTracker.releaseOneShot(oldest.value.residencySet) }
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
            motionV2: Bool = false,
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
            wireOutBuffer: MTLBuffer?,
            syncRawPrev: Bool = false,
            dirtyHintMask: UInt64 = RetinaFrame.fullMask,
            sustainedMask: UInt64 = 0,
            exactMask: UInt64 = 0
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
                let rowFP = cacheRowFPBuf.contents().assumingMemoryBound(to: UInt32.self)
                cache.rowFingerprints.withUnsafeBufferPointer { src in
                    let n = min(src.count, activeCacheCount * F.rows)
                    if n > 0 { memcpy(rowFP, src.baseAddress!, n * 4) }
                }
                syncedCacheVersion = cache.version
            }

            runs += 1
            lastWasCold = runs <= 2
            guard let bound = texture(for: surface) else { return nil }
            let ephemeralSurface = IOSurfaceGetID(surface) == 0
            defer {
                if ephemeralSurface, #available(macOS 15.0, *) {
                    ResidencyTracker.releaseOneShot(bound.residencySet)
                }
            }
            let wireRS = wireOutBuffer.flatMap { wireResidencySet(for: $0) }

            memset(stripInfoBuf.contents(), 0, F.count * MemoryLayout<StripInfo>.stride)
            memset(plansBuf.contents(), 0, F.count * MemoryLayout<MotionPlanGPU>.stride)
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

            let effDirty = (dirtyHintMask == 0 ? F.fullMask : (dirtyHintMask & F.fullMask))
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
            params.dirtyHintLo = UInt32(truncatingIfNeeded: effDirty)
            params.dirtyHintHi = UInt32(truncatingIfNeeded: effDirty >> 32)
            params.motionV2 = (motionV2 && motionCopies) ? 1 : 0
            params.sustainedLo = UInt32(truncatingIfNeeded: sustainedMask)
            params.sustainedHi = UInt32(truncatingIfNeeded: sustainedMask >> 32)
            params.exactLo = UInt32(truncatingIfNeeded: exactMask)
            params.exactHi = UInt32(truncatingIfNeeded: exactMask >> 32)

            commitResidencyIfNeeded()
            let rawSyncTarget: MTLBuffer? = (syncRawPrev && hasPrev) ? rawPrev.flatMap { refBuffer($0) } : nil
            let useV2 = motionV2 && motionCopies

            #if compiler(>=6.2)
            if #available(macOS 26.0, *), let m4 = metal4Storage as? Metal4State {
                guard executeMetal4(
                    m4: m4, bound: bound, wireResidencySet: wireRS,
                    diffBuf: diffBuf, prevBuf: prevBuf, nextBuf: nextBuf, rawBuf: rawBuf,
                    rawSyncTarget: rawSyncTarget, cBuf: cBuf, activeCacheCount: activeCacheCount,
                    hasPrev: hasPrev, depth8: depth8, motionCopies: motionCopies, motionV2: useV2,
                    photoEnabled: photoEnabled, photoRank: photoRank,
                    chromaEnabled: chromaEnabled, qualityMode: qualityMode,
                    wireOutBuffer: wireOutBuffer, params: params
                ) else { return nil }
                return buildFrameResult()
            }
            #endif

            guard let cb = queue.makeCommandBuffer() else { return nil }
            if #available(macOS 15.0, *) {
                if let texRS = bound.residencySet as? MTLResidencySet { cb.useResidencySet(texRS) }
                if let wrs = wireRS as? MTLResidencySet { cb.useResidencySet(wrs) }
            }
            if let rawTarget = rawSyncTarget {
                guard let blit = cb.makeBlitCommandEncoder() else { return nil }
                blit.copy(from: prevBuf, sourceOffset: 0, to: rawTarget, destinationOffset: 0, size: F.stripBytes * F.count)
                blit.endEncoding()
            }
            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            let tex = bound.texture
            let tex4 = bound.texture4
            let pLen = MemoryLayout<FrameParams>.stride

            // 1. Tile-early-exit diff + exact 1800-tile equality (+ forced mask).
            if let vec4PSO = diffTilesVec4PSO {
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
                enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                if hasPrev, let cBuf {
                    enc.setComputePipelineState(cacheMatchPSO)
                    enc.setTexture(tex, index: 0)
                    enc.setBuffer(stripInfoBuf, offset: 0, index: 0)
                    enc.setBuffer(cacheMetaBuf, offset: 0, index: 1)
                    enc.setBuffer(cBuf, offset: 0, index: 2)
                    enc.setBuffer(reuseSlotsBuf, offset: 0, index: 3)
                    enc.setBytes(&params, length: pLen, index: 4)
                    enc.setBuffer(cacheRowFPBuf, offset: 0, index: 5)
                    enc.setBuffer(plansBuf, offset: 0, index: 6)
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
                enc.setTexture(tex4, index: 0)
                enc.setBuffer(prevBuf, offset: 0, index: 0)
                enc.setBuffer(plansBuf, offset: 0, index: 1)
                enc.setBuffer(dispatchListsBuf, offset: 0, index: 2)
                enc.setBuffer(dirtyResBuf, offset: 0, index: 3)
                enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indMotionPack,
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            }

            // 6B. Indirect Tag 10 motion-v2 bit-plane residual blocks.
            if hasPrev && useV2 {
                enc.setComputePipelineState(motionV2BlocksPSO)
                enc.setTexture(tex, index: 0)
                enc.setBuffer(prevBuf, offset: 0, index: 0)
                enc.setBuffer(plansBuf, offset: 0, index: 1)
                enc.setBuffer(dispatchListsBuf, offset: 0, index: 2)
                enc.setBuffer(blockOutBuf, offset: 0, index: 3)
                enc.setBuffer(blockSizesBuf, offset: 0, index: 4)
                enc.dispatchThreadgroups(indirectBuffer: indirectArgsBuf, indirectBufferOffset: Self.indMotionV2,
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            // 7. Indirect ref carry/REUSE/motion/lossless copy (only touched strips!).
            enc.setComputePipelineState(refCopyPSO)
            enc.setTexture(tex4, index: 0)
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
                    enc.setTexture(tex4, index: 0)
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
                    enc.setTexture(tex4, index: 0)
                    enc.setBuffer(plansBuf, offset: 0, index: 0)
                    enc.setBuffer(dispatchListsBuf, offset: 0, index: 1)
                    enc.setBuffer(ycocgBuf, offset: 0, index: 2)
                    enc.setBuffer(nextBuf, offset: 0, index: 3)
                    enc.setBytes(&params, length: pLen, index: 4)
                    enc.setBuffer(rawBuf, offset: 0, index: 5)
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
            if photoEnabled || (chromaEnabled && qualityMode.usesChroma) || useV2 {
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
                enc.setBuffer(reuseSlotsBuf, offset: 0, index: 9)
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
            return buildFrameResult()
        }

        private func buildFrameResult() -> FrameResult {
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

        #if compiler(>=6.2)
        /// Native Metal 4 single-encoder pipeline (`MTL4CommandQueue` + reusable `MTL4CommandAllocator`/buffer +
        /// two-level lean `MTLResidencySet` + GPU-only `MTLSharedEvent` IOSurface fence bridge + concurrent waves).
        @available(macOS 26.0, *)
        private func executeMetal4(
            m4: Metal4State,
            bound: BoundTex,
            wireResidencySet: AnyObject?,
            diffBuf: MTLBuffer,
            prevBuf: MTLBuffer,
            nextBuf: MTLBuffer,
            rawBuf: MTLBuffer,
            rawSyncTarget: MTLBuffer?,
            cBuf: MTLBuffer?,
            activeCacheCount: Int,
            hasPrev: Bool,
            depth8: Bool,
            motionCopies: Bool,
            motionV2: Bool,
            photoEnabled: Bool,
            photoRank: Bool,
            chromaEnabled: Bool,
            qualityMode: RetinaQualityMode,
            wireOutBuffer: MTLBuffer?,
            params: FrameParams
        ) -> Bool {
            m4.paramsBuf.contents().storeBytes(of: params, as: FrameParams.self)
            let pAddr = m4.paramsBuf.gpuAddress
            let indBase = indirectArgsBuf.gpuAddress
            let tex = bound.texture
            let texID = tex.gpuResourceID
            let tex4ID = bound.texture4.gpuResourceID
            let at = m4.argTable

            m4.allocator.reset()
            m4.commandBuffer.beginCommandBuffer(allocator: m4.allocator)
            if let texRS = bound.residencySet as? MTLResidencySet {
                m4.commandBuffer.useResidencySet(texRS)
            }
            if let wireRS = wireResidencySet as? MTLResidencySet {
                m4.commandBuffer.useResidencySet(wireRS)
            }
            guard let enc = m4.commandBuffer.makeComputeCommandEncoder() else {
                m4.commandBuffer.endCommandBuffer()
                return false
            }
            enc.setArgumentTable(at)

            // 0. Unified GPU blit for lazy rawPrev sync: overlaps concurrently with Passes 1..5 unless diffBuf == rawTarget.
            var deferredBlitPending = false
            if let rawTarget = rawSyncTarget {
                enc.copy(sourceBuffer: prevBuf, sourceOffset: 0,
                         destinationBuffer: rawTarget, destinationOffset: 0,
                         size: F.stripBytes * F.count)
                if diffBuf === rawTarget {
                    enc.barrier(afterEncoderStages: .blit, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                } else {
                    deferredBlitPending = true
                }
            }

            // 1. Tile-early-exit diff + exact 1800-tile equality (+ forced mask + dirtyRects strip filter).
            if let vec4PSO = diffTilesVec4PSO {
                enc.setComputePipelineState(vec4PSO)
                at.setTexture(tex4ID, index: 0)
            } else {
                enc.setComputePipelineState(diffTilesPSO)
                at.setTexture(texID, index: 0)
            }
            at.setAddress(diffBuf.gpuAddress, index: 0)
            at.setAddress(stripInfoBuf.gpuAddress, index: 1)
            at.setAddress(pAddr, index: 2)
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: 40, height: F.count, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

            // 2. Strip cache fingerprinting & GPU exact-match REUSE.
            if activeCacheCount > 0 {
                enc.setComputePipelineState(fingerprintPSO)
                at.setTexture(texID, index: 0)
                at.setAddress(stripInfoBuf.gpuAddress, index: 0)
                at.setAddress(pAddr, index: 1)
                enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: 2, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                // Always barrier after fingerprint: fpLo/fpHi share StripInfo's 56-byte cache line with classify atomics.
                enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                if hasPrev, let cBuf {
                    enc.setComputePipelineState(cacheMatchPSO)
                    at.setTexture(texID, index: 0)
                    at.setAddress(stripInfoBuf.gpuAddress, index: 0)
                    at.setAddress(cacheMetaBuf.gpuAddress, index: 1)
                    at.setAddress(cBuf.gpuAddress, index: 2)
                    at.setAddress(reuseSlotsBuf.gpuAddress, index: 3)
                    at.setAddress(pAddr, index: 4)
                    at.setAddress(cacheRowFPBuf.gpuAddress, index: 5)
                    at.setAddress(plansBuf.gpuAddress, index: 6)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: F.count, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                }
            }

            // 3. Motion search + GPU majority-vote hint + shifted-exact eval.
            if hasPrev && motionCopies {
                enc.setComputePipelineState(motionSearchPSO)
                at.setTexture(texID, index: 0)
                at.setAddress(prevBuf.gpuAddress, index: 0)
                at.setAddress(diffBuf.gpuAddress, index: 1)
                at.setAddress(stripInfoBuf.gpuAddress, index: 2)
                at.setAddress(reuseSlotsBuf.gpuAddress, index: 3)
                at.setAddress(skipMotionBuf.gpuAddress, index: 4)
                at.setAddress(votesBuf.gpuAddress, index: 5)
                at.setAddress(pAddr, index: 6)
                enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: F.count, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                enc.setComputePipelineState(motionHintPSO)
                at.setAddress(stripInfoBuf.gpuAddress, index: 0)
                at.setAddress(reuseSlotsBuf.gpuAddress, index: 1)
                at.setAddress(votesBuf.gpuAddress, index: 2)
                at.setAddress(hintBuf.gpuAddress, index: 3)
                at.setAddress(pAddr, index: 4)
                enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
            }

            enc.setComputePipelineState(motionEvalPSO)
            at.setTexture(texID, index: 0)
            at.setAddress(prevBuf.gpuAddress, index: 0)
            at.setAddress(diffBuf.gpuAddress, index: 1)
            at.setAddress(stripInfoBuf.gpuAddress, index: 2)
            at.setAddress(votesBuf.gpuAddress, index: 3)
            at.setAddress(hintBuf.gpuAddress, index: 4)
            at.setAddress(reuseSlotsBuf.gpuAddress, index: 5)
            at.setAddress(plansBuf.gpuAddress, index: 6)
            at.setAddress(pAddr, index: 7)
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: F.count, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

            // 4. Indirect Smart Sharp Text classifier.
            if chromaEnabled && qualityMode.usesChroma && qualityMode.protectsText {
                enc.setComputePipelineState(classifyPlanPSO)
                at.setAddress(stripInfoBuf.gpuAddress, index: 0)
                at.setAddress(reuseSlotsBuf.gpuAddress, index: 1)
                at.setAddress(plansBuf.gpuAddress, index: 2)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 3)
                at.setAddress(indBase, index: 4)
                at.setAddress(pAddr, index: 5)
                enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                enc.setComputePipelineState(classifyPSO)
                at.setTexture(texID, index: 0)
                at.setAddress(diffBuf.gpuAddress, index: 0)
                at.setAddress(stripInfoBuf.gpuAddress, index: 1)
                at.setAddress(reuseSlotsBuf.gpuAddress, index: 2)
                at.setAddress(plansBuf.gpuAddress, index: 3)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 4)
                at.setAddress(pAddr, index: 5)
                enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indClassify),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
                enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
            }

            // 5. Strip routing + compact indirect dispatch list builder.
            enc.setComputePipelineState(routeStripsPSO)
            at.setAddress(stripInfoBuf.gpuAddress, index: 0)
            at.setAddress(reuseSlotsBuf.gpuAddress, index: 1)
            at.setAddress(plansBuf.gpuAddress, index: 2)
            at.setAddress(dispatchListsBuf.gpuAddress, index: 3)
            at.setAddress(indBase, index: 4)
            at.setAddress(compactSizesBuf.gpuAddress, index: 5)
            at.setAddress(pAddr, index: 6)
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.barrier(afterEncoderStages: deferredBlitPending ? [.dispatch, .blit] : .dispatch,
                        beforeEncoderStages: .dispatch, visibilityOptions: .device)

            // --- CONCURRENT WAVE A ---
            // All dispatches below write to strictly disjoint buffers / 512-byte-aligned tiles and run in parallel
            // across Apple Silicon GPU cores in Metal 4!
            let mayEmitPhoto = photoEnabled && !(chromaEnabled && qualityMode.usesChroma && !qualityMode.protectsText)
            let needRank = mayEmitPhoto && !depth8 && photoRank
            let activeChroma = chromaEnabled && qualityMode.usesChroma

            // 6. Indirect motion dirty-tile residual pack (writes dirtyResBuf, 128-bit vec4 read).
            if hasPrev && motionCopies {
                enc.setComputePipelineState(motionPackPSO)
                at.setTexture(tex4ID, index: 0)
                at.setAddress(prevBuf.gpuAddress, index: 0)
                at.setAddress(plansBuf.gpuAddress, index: 1)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 2)
                at.setAddress(dirtyResBuf.gpuAddress, index: 3)
                enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indMotionPack),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            }

            // 6B. Indirect Tag 10 motion-v2 bit-plane residual blocks (writes disjoint blockOut strips).
            if hasPrev && motionV2 {
                enc.setComputePipelineState(motionV2BlocksPSO)
                at.setTexture(texID, index: 0)
                at.setAddress(prevBuf.gpuAddress, index: 0)
                at.setAddress(plansBuf.gpuAddress, index: 1)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 2)
                at.setAddress(blockOutBuf.gpuAddress, index: 3)
                at.setAddress(blockSizesBuf.gpuAddress, index: 4)
                enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indMotionV2),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            // 7. Indirect ref carry/REUSE/motion/lossless copy (writes non-chroma nextBuf tiles + rawBuf, 128-bit vec4 read).
            enc.setComputePipelineState(refCopyPSO)
            at.setTexture(tex4ID, index: 0)
            at.setAddress(prevBuf.gpuAddress, index: 0)
            at.setAddress(nextBuf.gpuAddress, index: 1)
            at.setAddress(rawBuf.gpuAddress, index: 2)
            at.setAddress((cBuf ?? dummyBuf).gpuAddress, index: 3)
            at.setAddress(stripInfoBuf.gpuAddress, index: 4)
            at.setAddress(reuseSlotsBuf.gpuAddress, index: 5)
            at.setAddress(plansBuf.gpuAddress, index: 6)
            at.setAddress(dispatchListsBuf.gpuAddress, index: 7)
            at.setAddress(pAddr, index: 8)
            enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indRefCopy),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

            // 8A. Indirect Tag 8 rank histogram (128-bit vec4 read), OR 8B early when rank is unused.
            if needRank {
                enc.setComputePipelineState(rankHistPSO)
                at.setTexture(tex4ID, index: 0)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 0)
                at.setAddress(rankHistBuf.gpuAddress, index: 1)
                at.setAddress(rankMapBuf.gpuAddress, index: 2)
                at.setAddress(rankOkBuf.gpuAddress, index: 3)
                enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indRankHist),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else if mayEmitPhoto {
                enc.setComputePipelineState(photoEncodePSO)
                at.setTexture(texID, index: 0)
                at.setAddress(plansBuf.gpuAddress, index: 0)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 1)
                at.setAddress(rankMapBuf.gpuAddress, index: 2)
                at.setAddress(rankOkBuf.gpuAddress, index: 3)
                at.setAddress(blockOutBuf.gpuAddress, index: 4)
                at.setAddress(blockSizesBuf.gpuAddress, index: 5)
                enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indPhotoEncode),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            // 9A. Indirect YCoCg prep (writes ycocgBuf + disjoint chroma nextBuf tiles; 4:2:0 uses 128-bit vec4 read).
            if activeChroma {
                enc.setComputePipelineState(qualityMode.is420 ? ycocg420PrepPSO : ycocg422PrepPSO)
                at.setTexture(qualityMode.is420 ? tex4ID : texID, index: 0)
                at.setAddress(plansBuf.gpuAddress, index: 0)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 1)
                at.setAddress(ycocgBuf.gpuAddress, index: 2)
                at.setAddress(nextBuf.gpuAddress, index: 3)
                at.setAddress(pAddr, index: 4)
                if qualityMode.is420 { at.setAddress(rawBuf.gpuAddress, index: 5) }
                enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indYcocgPrep),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            }

            // --- CONCURRENT WAVE B ---
            if needRank || activeChroma {
                enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                if needRank {
                    enc.setComputePipelineState(photoEncodePSO)
                    at.setTexture(texID, index: 0)
                    at.setAddress(plansBuf.gpuAddress, index: 0)
                    at.setAddress(dispatchListsBuf.gpuAddress, index: 1)
                    at.setAddress(rankMapBuf.gpuAddress, index: 2)
                    at.setAddress(rankOkBuf.gpuAddress, index: 3)
                    at.setAddress(blockOutBuf.gpuAddress, index: 4)
                    at.setAddress(blockSizesBuf.gpuAddress, index: 5)
                    enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indPhotoEncode),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                if activeChroma {
                    if !qualityMode.is420 {
                        enc.setComputePipelineState(chroma422PSO)
                        at.setAddress(ycocgBuf.gpuAddress, index: 0)
                        at.setAddress(plansBuf.gpuAddress, index: 1)
                        at.setAddress(dispatchListsBuf.gpuAddress, index: 2)
                        at.setAddress(blockOutBuf.gpuAddress, index: 3)
                        at.setAddress(blockSizesBuf.gpuAddress, index: 4)
                    } else {
                        enc.setComputePipelineState(chroma420PSO)
                        at.setAddress(ycocgBuf.gpuAddress, index: 0)
                        at.setAddress(plansBuf.gpuAddress, index: 1)
                        at.setAddress(dispatchListsBuf.gpuAddress, index: 2)
                        at.setAddress(blockOutBuf.gpuAddress, index: 3)
                        at.setAddress(blockSizesBuf.gpuAddress, index: 4)
                        at.setAddress(pAddr, index: 5)
                    }
                    enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indChromaBlocks),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            }

            // 10. Indirect compaction + direct DR20 wire pack.
            if photoEnabled || activeChroma || motionV2 {
                enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                enc.setComputePipelineState(compactPSO)
                at.setAddress(plansBuf.gpuAddress, index: 0)
                at.setAddress(dispatchListsBuf.gpuAddress, index: 1)
                at.setAddress(rankHistBuf.gpuAddress, index: 2)
                at.setAddress(rankOkBuf.gpuAddress, index: 3)
                at.setAddress(blockOutBuf.gpuAddress, index: 4)
                at.setAddress(blockSizesBuf.gpuAddress, index: 5)
                at.setAddress(compactOutBuf.gpuAddress, index: 6)
                at.setAddress(compactSizesBuf.gpuAddress, index: 7)
                at.setAddress(pAddr, index: 8)
                at.setAddress(reuseSlotsBuf.gpuAddress, index: 9)
                enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indCompact),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                if let wireOutBuffer {
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                    enc.setComputePipelineState(packWirePlanPSO)
                    at.setAddress(stripInfoBuf.gpuAddress, index: 0)
                    at.setAddress(reuseSlotsBuf.gpuAddress, index: 1)
                    at.setAddress(plansBuf.gpuAddress, index: 2)
                    at.setAddress(compactSizesBuf.gpuAddress, index: 3)
                    at.setAddress(wireOutBuffer.gpuAddress, index: 4)
                    at.setAddress(wirePlanBuf.gpuAddress, index: 5)
                    at.setAddress(indBase, index: 6)
                    at.setAddress(pAddr, index: 7)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                    enc.setComputePipelineState(packWireAutoPSO)
                    at.setAddress(compactOutBuf.gpuAddress, index: 0)
                    at.setAddress(wireOutBuffer.gpuAddress, index: 1)
                    at.setAddress(wirePlanBuf.gpuAddress, index: 2)
                    enc.dispatchThreadgroups(indirectBuffer: indBase + UInt64(Self.indPackWire),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            } else {
                wirePlanBuf.contents().assumingMemoryBound(to: UInt32.self)[0] = 0
            }

            enc.endEncoding()
            m4.commandBuffer.endCommandBuffer()

            // GPU-only IOSurface fence bridge: Metal 3 queue acquires WindowServer's implicit kernel IOSurface fence
            // and signals `bridgeEvent` on the GPU; Metal 4 waits on `bridgeEvent` in GPU hardware with ZERO CPU
            // `IOSurfaceLock` stall and zero CPU wakeup bubble between WindowServer finish and Metal 4 start!
            guard let cbBridge = queue.makeCommandBuffer(),
                  let encBridge = cbBridge.makeComputeCommandEncoder()
            else { return false }
            encBridge.setComputePipelineState(iosurfaceFencePSO)
            encBridge.setTexture(tex, index: 0)
            encBridge.setBuffer(dummyBuf, offset: 0, index: 0)
            encBridge.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            encBridge.endEncoding()
            m4.bridgeCounter &+= 1
            let syncVal = m4.bridgeCounter
            cbBridge.encodeSignalEvent(m4.bridgeEvent, value: syncVal)
            cbBridge.commit()

            m4.lastCommitFailed = false
            let sem = DispatchSemaphore(value: 0)
            let opts = MTL4CommitOptions()
            opts.addFeedbackHandler { feedback in
                if feedback.error != nil { m4.lastCommitFailed = true }
                sem.signal()
            }
            m4.queue.waitForEvent(m4.bridgeEvent, value: syncVal)
            m4.queue.commit([m4.commandBuffer], options: opts)
            sem.wait()
            return !m4.lastCommitFailed
        }
        #endif

        /// Lightweight 1-thread Metal 4 keepalive (~0.15 ms) that keeps the core `MTLResidencySet` wired in macOS 27
        /// GPU page tables across brief idle/CPU-only gaps, eliminating 28-52 ms cold-wake stalls on movement start.
        func keepWarm() {
            #if compiler(>=6.2)
            guard #available(macOS 26.0, *), runs > 0, let m4 = metal4Storage as? Metal4State else { return }
            commitResidencyIfNeeded()
            m4.allocator.reset()
            m4.commandBuffer.beginCommandBuffer(allocator: m4.allocator)
            guard let enc = m4.commandBuffer.makeComputeCommandEncoder() else {
                m4.commandBuffer.endCommandBuffer()
                return
            }
            let at = m4.argTable
            enc.setArgumentTable(at)
            enc.setComputePipelineState(keepalivePSO)
            at.setAddress(dummyBuf.gpuAddress, index: 0)
            enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.endEncoding()
            m4.commandBuffer.endCommandBuffer()
            let sem = DispatchSemaphore(value: 0)
            let opts = MTL4CommitOptions()
            opts.addFeedbackHandler { _ in sem.signal() }
            m4.queue.commit([m4.commandBuffer], options: opts)
            sem.wait()
            #endif
        }
    }

    /// Adaptive GPU encode policy: keeps the Apple Silicon GPU encoder active unless sustained active GPU
    /// contention (5 consecutive active frames > 14 ms arriving within 150 ms of each other) threatens 60 fps.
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

        /// True when active GPU encode latency is elevated under system GPU contention (e.g. compositor/browser
        /// saturation) and the CPU encoder is measurably faster for interactive desktop/UI work.
        /// Auto-expires after 750 ms of GPU inactivity so a transient spike can never permanently lock out the GPU.
        func isContended(vsCPU cpuMs: Double?, now: Double? = nil, usesMetal4: Bool = false) -> Bool {
            guard let g = gpuMs else { return false }
            if let now, lastActiveAt >= 0, now - lastActiveAt > 0.75 { return false }
            if usesMetal4 {
                // Contended Metal 4 GPU frames yield to faster CPU encoding during interactive desktop/scroll bursts.
                if g > 11.0 { return true }
                if let c = cpuMs, c >= 4.0, g > 8.0, g > c * 1.45 { return true }
                return false
            }
            if g > 9.5 { return true }
            if let c = cpuMs, g > 6.5, g > c * 1.35 { return true }
            return false
        }

        mutating func useGPU() -> Bool {
            if usingGPU { return true }
            if probeFramesLeft > 0 { return true }
            countdown -= 1
            if countdown <= 0 {
                countdown = backoff
                probeFramesLeft = 2  // Count completed probes. Frames handled on the CPU do not consume one.
                return true
            }
            return false
        }

        mutating func record(ms: Double, failed: Bool, now: Double) {
            if !usingGPU, probeFramesLeft > 0 { probeFramesLeft -= 1 }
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
                if ms <= 12.0 {
                    gpuMs = gpuMs.map { $0 + (ms - $0) * 0.2 } ?? ms
                    if !usingGPU {
                        usingGPU = true
                        probeFramesLeft = 0
                        backoff = 60
                    }
                }
                return
            }
            if ms > 14.0 {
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
                if !usingGPU {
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
