#if os(macOS)
    import Compression
    import Foundation
    import Metal

    /// A decoded 5K frame that lives in VRAM (canonical reference of the GPU decode path). The buffer stays reserved
    /// for this frame until `releasePin()` or deinit: the decoder writes into it again two frames later and waits for
    /// the pin. Consumers hold the frame until their own GPU work that reads `buffer` has completed.
    public final class RetinaGPUFrame {
        public let buffer: MTLBuffer
        public let mask: UInt64
        public let number: UInt64
        /// Command buffer that produces this frame; consumers on the same queue are ordered after it.
        public let command: MTLCommandBuffer
        public var timing: RetinaTiming?
        /// 8-bit BGRA words instead of packed 10-bit RGB.
        public let depth8: Bool
        private let probe: MTLBuffer?
        private let lock = NSLock()
        private var onRelease: (() -> Void)?
        init(buffer: MTLBuffer, mask: UInt64, number: UInt64, command: MTLCommandBuffer, probe: MTLBuffer?,
             depth8: Bool = false, onRelease: @escaping () -> Void) {
            self.buffer = buffer
            self.depth8 = depth8
            self.mask = mask
            self.number = number
            self.command = command
            self.probe = probe
            self.onRelease = onRelease
        }
        /// Probe code (see `RetinaProbe`) read from the decoded frame, or -1. Valid once `command` has completed.
        public func probeCode() -> Int {
            guard command.status == .completed else { return -1 }
            return probeCodeUnchecked()
        }
        /// Same, without the status check: for completion handlers of later command buffers on the same queue (the
        /// GPU ran this frame's decode first, but its status may not read completed yet on that handler's thread).
        public func probeCodeUnchecked() -> Int {
            guard let probe else { return -1 }
            return RetinaProbe.decode(UnsafeRawPointer(probe.contents()), origin: 0, depth8: depth8)
        }
        public func releasePin() {
            lock.lock()
            let release = onRelease
            onRelease = nil
            lock.unlock()
            release?()
        }
        deinit { releasePin() }
    }

    /// Viewer decode path with the GPU holding the reference frames (two private MTLBuffers, ping-pong).
    /// The CPU only LZ4-decodes what is not already on the GPU: residual tiles of motion records, temporal residuals,
    /// and plain/horizontal/raw strips (horizontal's prefix sum runs on the CPU, because its predictor carries from the
    /// end of one row into the next). Clean scrolled or unchanged tiles are copied VRAM to VRAM, so a scroll no longer
    /// touches ~50 MB on the CPU nor crosses PCIe. Output is bit-identical to `RetinaDecoder` / `RetinaFastDecoder`
    /// (wrapping 32-bit adds of packed RGB10 words, same as the CPU `&+`).
    public final class RetinaGPUDecoder {
        typealias F = RetinaFrame
        private struct Command {
            var strip: UInt32, mode: UInt32  // mode 0 = motion record, 1 = temporal residual, 2 = motion v2 (Tag 10)
            var dx: Int32, dy: Int32
            var movedLo: UInt32, movedHi: UInt32, dirtyLo: UInt32, dirtyHi: UInt32
            var payload: UInt32, pad: UInt32  // payload offset in 32-bit words; mode 2: pad = splitInfo
        }
        /// Pins of the reference buffers, free staging slots, cancellation and GPU faults, under one condition
        /// so `cancel()` can wake every wait.
        private final class Gate: @unchecked Sendable {
            private let condition = NSCondition()
            private var held: [Bool], free: Int, cancelled = false, faulted = false
            init(slots: Int, refCount: Int) {
                held = [Bool](repeating: false, count: refCount)
                free = slots
            }
            private func ready() throws {
                if cancelled { throw CancellationError() }
                if faulted { throw VideoError.invalidFrame }
            }
            func takeSlot() throws {
                condition.lock()
                defer { condition.unlock() }
                while free == 0 && !cancelled && !faulted { condition.wait() }
                try ready()
                free -= 1
            }
            func returnSlot() {
                condition.lock()
                free += 1
                condition.broadcast()
                condition.unlock()
            }
            func pin(_ i: Int) throws {
                condition.lock()
                defer { condition.unlock() }
                while held[i] && !cancelled && !faulted { condition.wait() }
                try ready()
                held[i] = true
            }
            func unpin(_ i: Int) {
                condition.lock()
                held[i] = false
                condition.broadcast()
                condition.unlock()
            }
            func fault() {
                condition.lock()
                faulted = true
                condition.broadcast()
                condition.unlock()
            }
            func cancel() {
                condition.lock()
                cancelled = true
                condition.broadcast()
                condition.unlock()
            }
            func check() throws {
                condition.lock()
                defer { condition.unlock() }
                try ready()
            }
        }
        /// One photo strip for the `retina_photo` kernel: `base` is the word offset of its region (`RetinaPhoto.unpack`)
        /// in the payload buffer, `mode` the record's layout byte.
        private struct PhotoCommand { var strip: UInt32, base: UInt32, mode: UInt32, pad: UInt32 }
        /// One chroma strip (Tag 9 full-strip or tile-masked) for the 2-pass coalesced `retina_chroma_*` kernels.
        private struct ChromaCommand {
            var strip: UInt32, base: UInt32, mode: UInt32, blockCount: UInt32
            var maskLo: UInt32, maskHi: UInt32, tileCount: UInt32, tableOff: UInt32
        }
        private struct Copy { var source: UInt32, sourceIndex: UInt32, target: UInt32, targetIndex: UInt32 }
        private struct ChunkDesc { var srcOffset, srcSize, dstOffset, dstSize, flags, filter: UInt32 }
        static let maxChunks = F.count * RetinaChunked.count
        /// Staging bytes reserved per strip.
        static let jobBytes = max(F.stripBytes + 256, (RetinaPhoto.regionBytes + 255) & ~255)
        private final class Staging {
            var payload: MTLBuffer
            let commands: MTLBuffer, copies: MTLBuffer
            let chunkDescs: MTLBuffer, horizontalDescs: MTLBuffer, chunkStatus: MTLBuffer
            init?(device: MTLDevice) {
                let mode: MTLResourceOptions = RetinaGPUDecoder.managedStaging ? .storageModeManaged : .storageModeShared
                // A strip takes at most a photo region (the largest job: `RetinaPhoto.regionBytes`, including the plane tables).
                guard let p = device.makeBuffer(length: RetinaGPUDecoder.jobBytes * F.count, options: mode),
                      // Every strip is in at most two command lists of a frame (a Tag 10 strip with residuals: its
                      // unpack and its reconstruct), and every list of every batch starts 256-byte aligned.
                      let c = device.makeBuffer(length: 2 * F.count * MemoryLayout<Command>.stride + 64 * 256,
                                                options: .storageModeShared)
                else { return nil }
                guard let k = device.makeBuffer(length: 4 * F.count * MemoryLayout<Copy>.stride, options: .storageModeShared),
                      let d = device.makeBuffer(length: RetinaGPUDecoder.maxChunks * MemoryLayout<ChunkDesc>.stride,
                                                options: .storageModeShared),
                      let h = device.makeBuffer(length: RetinaGPUDecoder.maxChunks * MemoryLayout<ChunkDesc>.stride,
                                                options: .storageModeShared),
                      let st = device.makeBuffer(length: RetinaGPUDecoder.maxChunks * 4, options: .storageModeShared)
                else { return nil }
                payload = p
                commands = c
                copies = k
                chunkDescs = d
                horizontalDescs = h
                chunkStatus = st
            }
        }
        /// GPU LZ4 raw-block decode (one SIMD-group per chunk) and the per-chunk horizontal unfilter: kernels
        /// designed by Gemini 4 Neon High, verified byte-exact on Apple M4 Pro and AMD Radeon Pro 570.
        static let chunkSource = """
            #include <metal_stdlib>
            using namespace metal;

            enum ChunkFlags : uint {
                CHUNK_FLAG_LZ4 = 0u,
                CHUNK_FLAG_RAW = 1u, // Incompressible passthrough (srcSize == dstSize)
            };

            enum DecodeStatus : uint {
                STATUS_OK            = 0u,
                STATUS_INPUT_OOB     = 1u,
                STATUS_OUTPUT_OOB    = 2u,
                STATUS_BAD_OFFSET    = 3u,
                STATUS_SIZE_MISMATCH = 4u,
            };

            struct ChunkDesc {
                uint srcOffset; // 4-byte aligned offset into compressed buffer
                uint srcSize;   // Exact compressed payload size (unpadded)
                uint dstOffset; // 16-byte aligned offset into output buffer (row * 20480)
                uint dstSize;   // Exact decompressed byte count (R * 20480)
                uint flags;     // ChunkFlags
                uint filter;    // 0 = plain, 1 = horizontal, 2 = temporal
            };

            static inline uchar read_src(uint p, uint winStart, uint winEnd,
                                         threadgroup const uchar* sbuf,
                                         device const uchar* chunkSrc) {
                return (p >= winStart && p < winEnd) ? sbuf[p - winStart] : chunkSrc[p];
            }

            // Cooperative non-overlapping copy with 16B / 4B aligned fast paths.
            static inline void copy_nonoverlap(device uchar* dst, uint dstAbs,
                                               device const uchar* src, uint srcAbs,
                                               uint len, uint lane, uint sgWidth) {
                if (((dstAbs | srcAbs) & 15u) == 0u && len >= 16u) {
                    uint n16 = len >> 4;
                    device uint4* d16 = reinterpret_cast<device uint4*>(dst);
                    device const uint4* s16 = reinterpret_cast<device const uint4*>(src);
                    for (uint i = lane; i < n16; i += sgWidth) d16[i] = s16[i];
                    uint tail = n16 << 4;
                    if (tail + lane < len) dst[tail + lane] = src[tail + lane];
                } else if (((dstAbs | srcAbs) & 3u) == 0u && len >= 4u) {
                    uint n4 = len >> 2;
                    device uint* d4 = reinterpret_cast<device uint*>(dst);
                    device const uint* s4 = reinterpret_cast<device const uint*>(src);
                    for (uint i = lane; i < n4; i += sgWidth) d4[i] = s4[i];
                    uint tail = n4 << 2;
                    if (tail + lane < len) dst[tail + lane] = src[tail + lane];
                } else {
                    for (uint i = lane; i < len; i += sgWidth) dst[i] = src[i];
                }
            }

            // Dispatch: threadgroupsPerGrid = (chunkCount, 1, 1)
            //           threadsPerThreadgroup = (pso.threadExecutionWidth, 1, 1) // 64 on Polaris
            kernel void lz4_decode_chunks(
                device const uchar*     src      [[buffer(0)]],
                device const ChunkDesc* descs    [[buffer(1)]],
                device uchar*           dst      [[buffer(2)]],
                device uint*            statuses [[buffer(3)]],
                uint chunkId [[threadgroup_position_in_grid]],
                uint lane    [[thread_index_in_simdgroup]],
                uint sgWidth [[threads_per_simdgroup]]
            ) {
                const ChunkDesc desc = descs[chunkId];
                device const uchar* chunkSrc = src + desc.srcOffset;
                device uchar*       chunkDst = dst + desc.dstOffset;
                const uint srcSize = desc.srcSize;
                const uint dstSize = desc.dstSize;

                // Uncompressed fallback
                if ((desc.flags & CHUNK_FLAG_RAW) != 0u) {
                    if (srcSize != dstSize) {
                        if (lane == 0u) statuses[chunkId] = STATUS_SIZE_MISMATCH;
                        return;
                    }
                    copy_nonoverlap(chunkDst, desc.dstOffset, chunkSrc, desc.srcOffset,
                                    dstSize, lane, sgWidth);
                    if (lane == 0u) statuses[chunkId] = STATUS_OK;
                    return;
                }

                if (srcSize == 0u) {
                    if (lane == 0u) statuses[chunkId] = (dstSize == 0u) ? STATUS_OK : STATUS_INPUT_OOB;
                    return;
                }

                threadgroup uchar sbuf[256];
                uint winStart = 0xFFFFFFFFu;
                uint winEnd   = 0u;
                uint inPos    = 0u;
                uint outPos   = 0u;

                while (true) {
                    // Cooperatively prefetch 256B of compressed stream into LDS when <32B left
                    if (winEnd < srcSize && (inPos < winStart || inPos >= winEnd || (winEnd - inPos) < 32u)) {
                        winStart = inPos & ~3u;
                        winEnd   = min(winStart + 256u, srcSize);
                        if (((desc.srcOffset | winStart) & 3u) == 0u && winStart + 256u <= srcSize) {
                            device const uint* s32 = reinterpret_cast<device const uint*>(chunkSrc + winStart);
                            threadgroup uint*  b32 = reinterpret_cast<threadgroup uint*>(sbuf);
                            for (uint i = lane; i < 64u; i += sgWidth) b32[i] = s32[i];
                        } else {
                            uint cnt = winEnd - winStart;
                            for (uint i = lane; i < cnt; i += sgWidth) sbuf[i] = chunkSrc[winStart + i];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    // Lane 0 parses one full sequence (literals + optional match) with strict bounds checks
                    uint litInPos = 0u, litLen = 0u, offset = 0u, matchLen = 0u;
                    uint nextInPos = 0u, isDone = 0u, status = STATUS_OK;

                    if (lane == 0u) {
                        if (inPos >= srcSize) {
                            status = STATUS_INPUT_OOB;
                        } else {
                            uint p = inPos;
                            uchar token = read_src(p++, winStart, winEnd, sbuf, chunkSrc);
                            uint remDst = dstSize - outPos;
                            uint ll = uint(token >> 4);

                            if (ll > remDst) {
                                status = STATUS_OUTPUT_OOB;
                            } else if (ll == 15u) {
                                while (true) {
                                    if (p >= srcSize) { status = STATUS_INPUT_OOB; break; }
                                    uchar b = read_src(p++, winStart, winEnd, sbuf, chunkSrc);
                                    if (uint(b) > remDst - ll) { status = STATUS_OUTPUT_OOB; break; }
                                    ll += uint(b);
                                    if (b != 255u) break;
                                }
                            }

                            if (status == STATUS_OK) {
                                if (ll > srcSize - p) {
                                    status = STATUS_INPUT_OOB;
                                } else {
                                    litInPos = p;
                                    litLen   = ll;
                                    p       += ll;

                                    if (p == srcSize) {
                                        isDone    = 1u;
                                        nextInPos = p;
                                    } else if (srcSize - p < 2u) {
                                        status = STATUS_INPUT_OOB;
                                    } else {
                                        uint b0 = uint(read_src(p,      winStart, winEnd, sbuf, chunkSrc));
                                        uint b1 = uint(read_src(p + 1u, winStart, winEnd, sbuf, chunkSrc));
                                        p += 2u;
                                        uint off = b0 | (b1 << 8);
                                        uint afterLit = outPos + ll;
                                        if (off == 0u || off > afterLit) {
                                            status = STATUS_BAD_OFFSET;
                                        } else {
                                            uint remMatch = dstSize - afterLit;
                                            uint ml = uint(token & 0x0Fu) + 4u;
                                            if (ml > remMatch) {
                                                status = STATUS_OUTPUT_OOB;
                                            } else if ((token & 0x0Fu) == 15u) {
                                                while (true) {
                                                    if (p >= srcSize) { status = STATUS_INPUT_OOB; break; }
                                                    uchar b = read_src(p++, winStart, winEnd, sbuf, chunkSrc);
                                                    if (uint(b) > remMatch - ml) { status = STATUS_OUTPUT_OOB; break; }
                                                    ml += uint(b);
                                                    if (b != 255u) break;
                                                }
                                            }
                                            if (status == STATUS_OK) {
                                                offset    = off;
                                                matchLen  = ml;
                                                nextInPos = p;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Wave-level broadcast via SGPR (v_readfirstlane_b32 on Polaris, zero LDS/barrier)
                    status = simd_broadcast(status, 0);
                    if (status != STATUS_OK) {
                        if (lane == 0u) statuses[chunkId] = status;
                        return;
                    }
                    litInPos  = simd_broadcast(litInPos, 0);
                    litLen    = simd_broadcast(litLen, 0);
                    offset    = simd_broadcast(offset, 0);
                    matchLen  = simd_broadcast(matchLen, 0);
                    nextInPos = simd_broadcast(nextInPos, 0);
                    isDone    = simd_broadcast(isDone, 0);

                    if (litLen > 0u) {
                        copy_nonoverlap(chunkDst + outPos, desc.dstOffset + outPos,
                                        chunkSrc + litInPos, desc.srcOffset + litInPos,
                                        litLen, lane, sgWidth);
                        outPos += litLen;
                    }

                    if (isDone != 0u) {
                        if (lane == 0u) {
                            statuses[chunkId] = (outPos == dstSize) ? STATUS_OK : STATUS_SIZE_MISMATCH;
                        }
                        return;
                    }

                    // Ensure prior dst writes from all lanes are visible before match reads
                    threadgroup_barrier(mem_flags::mem_device);

                    const uint matchSrc = outPos - offset;
                    const uint dstAbs   = desc.dstOffset + outPos;

                    if (offset >= matchLen) {
                        // Non-overlapping match
                        copy_nonoverlap(chunkDst + outPos, dstAbs,
                                        chunkDst + matchSrc, desc.dstOffset + matchSrc,
                                        matchLen, lane, sgWidth);
                    } else if (offset == 1u) {
                        // RLE single-byte fill (e.g., zeroed temporal residual runs) -> 16B stores
                        uchar b = chunkDst[matchSrc];
                        uint4 pat4 = uint4(uint(b) * 0x01010101u);
                        uint lead = min((16u - (dstAbs & 15u)) & 15u, matchLen);
                        if (lane < lead) chunkDst[outPos + lane] = b;
                        uint rem = matchLen - lead;
                        uint n16 = rem >> 4;
                        device uint4* d16 = reinterpret_cast<device uint4*>(chunkDst + outPos + lead);
                        for (uint i = lane; i < n16; i += sgWidth) d16[i] = pat4;
                        uint tail = lead + (n16 << 4);
                        if (tail + lane < matchLen) chunkDst[outPos + tail + lane] = b;
                    } else if (offset == 4u) {
                        // Repeating 32-bit ARGB2101010 pixel fill -> 16B stores when 4B-aligned
                        uint pat = uint(chunkDst[matchSrc])            |
                                   (uint(chunkDst[matchSrc + 1u]) << 8)  |
                                   (uint(chunkDst[matchSrc + 2u]) << 16) |
                                   (uint(chunkDst[matchSrc + 3u]) << 24);
                        if ((dstAbs & 3u) == 0u) {
                            uint lead = (16u - (dstAbs & 15u)) & 15u;
                            if (lead > matchLen) lead = matchLen & ~3u;
                            device uint* d4 = reinterpret_cast<device uint*>(chunkDst + outPos);
                            if (lane < (lead >> 2)) d4[lane] = pat;
                            uint rem = matchLen - lead;
                            uint n16 = rem >> 4;
                            device uint4* d16 = reinterpret_cast<device uint4*>(chunkDst + outPos + lead);
                            uint4 pat4 = uint4(pat);
                            for (uint i = lane; i < n16; i += sgWidth) d16[i] = pat4;
                            uint tail = lead + (n16 << 4);
                            if (tail + lane < matchLen) {
                                chunkDst[outPos + tail + lane] = uchar((pat >> ((lane & 3u) * 8u)) & 0xFFu);
                            }
                        } else {
                            for (uint i = lane; i < matchLen; i += sgWidth) {
                                chunkDst[outPos + i] = uchar((pat >> ((i & 3u) * 8u)) & 0xFFu);
                            }
                        }
                    } else if (((dstAbs | offset) & 3u) == 0u) {
                        // Periodic 4B-aligned overlap (offset == 8, 12, 16, ...): zero RAW hazard
                        uint wOff = offset >> 2;
                        uint wLen = matchLen >> 2;
                        device uint*       d4 = reinterpret_cast<device uint*>(chunkDst + outPos);
                        device const uint* s4 = reinterpret_cast<device const uint*>(chunkDst + matchSrc);
                        uint r = lane % wOff;
                        uint step = sgWidth % wOff;
                        for (uint w = lane; w < wLen; w += sgWidth) {
                            d4[w] = s4[r];
                            r += step;
                            if (r >= wOff) r -= wOff;
                        }
                        uint tail = wLen << 2;
                        if (tail + lane < matchLen) {
                            chunkDst[outPos + tail + lane] = chunkDst[matchSrc + ((tail + lane) % offset)];
                        }
                    } else {
                        // General periodic overlap: dst[outPos + i] == dst[matchSrc + (i % offset)]
                        uint r = lane % offset;
                        uint step = sgWidth % offset;
                        for (uint i = lane; i < matchLen; i += sgWidth) {
                            chunkDst[outPos + i] = chunkDst[matchSrc + r];
                            r += step;
                            if (r >= offset) r -= offset;
                        }
                    }

                    outPos += matchLen;
                    inPos   = nextInPos;
                }
            }

            // Deliverable 4: Single-pass in-place horizontal left-predictor scan per chunk.
            // Computes 4 independent mod-2^32 inclusive prefix sums over uint4 elements.
            // Dispatch: threadgroupsPerGrid = (chunkCount, 1, 1), threadsPerThreadgroup = (256, 1, 1)
            kernel void horiz_unfilter_chunks(
                device uint4*           dst   [[buffer(0)]],
                device const ChunkDesc* descs [[buffer(1)]],
                uint chunkId [[threadgroup_position_in_grid]],
                uint tid     [[thread_index_in_threadgroup]],
                uint lane    [[thread_index_in_simdgroup]],
                uint sgId    [[simdgroup_index_in_threadgroup]],
                uint sgWidth [[threads_per_simdgroup]]
            ) {
                const ChunkDesc desc = descs[chunkId];
                if (desc.filter != 1u) return;

                device uint4* data = dst + (desc.dstOffset >> 4);
                const uint numVec4 = desc.dstSize >> 4;
                const uint numSG   = 256u / sgWidth; // 4 on Polaris (wave64), 8 on Apple Silicon

                threadgroup uint4 sgTotals[2][8]; // Double-buffered to avoid a 2nd barrier per tile
                uint4 carry = uint4(0u);
                uint  ping  = 0u;

                for (uint base = 0u; base < numVec4; base += 256u) {
                    uint idx = base + tid;
                    uint4 v = (idx < numVec4) ? data[idx] : uint4(0u);

                    // Exact mod-2^32 wrapping inclusive prefix sum within each wave64
                    v.x = simd_prefix_inclusive_sum(v.x);
                    v.y = simd_prefix_inclusive_sum(v.y);
                    v.z = simd_prefix_inclusive_sum(v.z);
                    v.w = simd_prefix_inclusive_sum(v.w);

                    if (lane == sgWidth - 1u) sgTotals[ping][sgId] = v;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint4 prefix = carry;
                    for (uint s = 0u; s < sgId; ++s) prefix += sgTotals[ping][s];
                    if (idx < numVec4) data[idx] = v + prefix;

                    for (uint s = 0u; s < numSG; ++s) carry += sgTotals[ping][s];
                    ping ^= 1u;
                }
            }

            """
        static let source = """
            #include <metal_stdlib>
            using namespace metal;
            struct Command { uint strip; uint mode; int dx; int dy; uint movedLo; uint movedHi; uint dirtyLo; uint dirtyHi; uint payload; uint pad; };
            constant uint W = 5120u, ROWS = 64u;
            // Whole-strip copies inside VRAM (carry, REUSE, STASH) with shader cores: the blit engine moved these at
            // ~22 GB/s on a Radeon Pro 570. source/target: 0 = prior frame, 1 = frame being built, 2 = strip stash.
            // source 3 | rA << 8 (Tag 11, row-phase reuse): rows [0, rA) are the last rA rows of stash slot
            // sourceIndex & 0xFFFF, rows [rA, 64) the first 64 - rA rows of stash slot sourceIndex >> 16.
            struct Copy { uint source; uint sourceIndex; uint target; uint targetIndex; };
            kernel void retina_copy(device const uint4* prior [[buffer(0)]], device uint4* dst [[buffer(1)]],
                                    device uint4* stash [[buffer(2)]], device const Copy* copies [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
                const uint N = 5120u * 64u / 4u;
                if (gid.x >= N) return;
                Copy c = copies[gid.y];
                uint4 v;
                if ((c.source & 0xFFu) == 3u) {
                    // One load whose index is in range on either side of the phase.
                    const uint shift = (c.source >> 8u) * (5120u / 4u);
                    const bool tail = gid.x < shift;
                    v = stash[(tail ? c.sourceIndex & 0xFFFFu : c.sourceIndex >> 16u) * N + (tail ? N - shift + gid.x : gid.x - shift)];
                } else {
                    v = c.source == 0u ? prior[c.sourceIndex * N + gid.x] : stash[c.sourceIndex * N + gid.x];
                }
                if (c.target == 1u) { dst[c.targetIndex * N + gid.x] = v; } else { stash[c.targetIndex * N + gid.x] = v; }
            }
            kernel void retina_reconstruct(device const uint* prior [[buffer(0)]], device uint4* dst [[buffer(1)]],
                                           device const uint4* payload [[buffer(2)]], device const Command* cmds [[buffer(3)]],
                                           uint3 gid [[thread_position_in_grid]]) {
                const uint W4 = W >> 2u;  // 1280 uint4s per row (32 per 128-px tile)
                uint x4 = gid.x, y = gid.y;
                if (x4 >= W4 || y >= ROWS) return;
                Command c = cmds[gid.z];
                uint row = c.strip * ROWS + y;
                uint at4 = row * W4 + x4;
                device const uint4* prior4 = reinterpret_cast<device const uint4*>(prior);
                uint pay4 = c.payload >> 2u;
                if (c.mode == 1u) { dst[at4] = prior4[at4] + payload[pay4 + y * W4 + x4]; return; }
                uint col = x4 >> 5u;
                uint bit = 1u << (col & 31u);
                bool moved = ((col < 32u ? c.movedLo : c.movedHi) & bit) != 0u;
                bool dirty = ((col < 32u ? c.dirtyLo : c.dirtyHi) & bit) != 0u;
                // Mode 2 (Tag 10): `pad` is the record's splitInfo. With a seam only the rows on its moving side
                // shift (0x80 | y0: rows from y0 down, 0xC0 | y0: rows above y0); the others predict in place.
                if (c.mode == 2u && c.pad != 0u) {
                    const uint seam = c.pad & 0x3Fu;
                    moved = moved && ((c.pad & 0x40u) != 0u ? y < seam : y >= seam);
                }
                int sx = int(x4 << 2u) + (moved ? c.dx : 0);
                uint sy = uint(int(row) + (moved ? c.dy : 0));
                uint4 value;
                if ((uint(sx) & 3u) == 0u) {
                    value = prior4[sy * W4 + (uint(sx) >> 2u)];
                } else {
                    device const uint* p = prior + sy * W + uint(sx);
                    value = uint4(p[0], p[1], p[2], p[3]);
                }
                if (dirty) {
                    uint before = col < 32u ? popcount(c.dirtyLo & (bit - 1u))
                                            : popcount(c.dirtyLo) + popcount(c.dirtyHi & (bit - 1u));
                    const uint4 r = payload[pay4 + before * (ROWS * 32u) + y * 32u + (x4 & 31u)];
                    // Tag 10 residuals are per-byte differences (no carry between the four bytes of a word).
                    if (c.mode == 2u) { value = ((value & 0x7F7F7F7Fu) + (r & 0x7F7F7F7Fu)) ^ ((value ^ r) & 0x80808080u); }
                    else { value += r; }
                }
                dst[at4] = value;
            }
            // Photo strips (RetinaPhoto): the CPU runs only the plane coder and leaves a region (RetinaPhoto.unpack)
            // with rows 0 and 1 finished, a table of the planes present per 2048-pixel block, and those planes; the
            // kernels after this string do the rest. Field arithmetic as in CRetinaPhoto/retina_photo.c; the C
            // reference of what the two kernels compute together is `rebuild` in bench/vc2/photofuzz.c.
            struct PhotoCmd { uint strip; uint base; uint mode; uint pad; };
            static inline uint p_add10(uint a, uint b) { return ((a & 0x5FF7FDFFu) + (b & 0x5FF7FDFFu)) ^ ((a ^ b) & 0xA0080200u); }
            static inline uint p_sub10(uint a, uint b) { return ((a | 0xA0080200u) - (b & 0x5FF7FDFFu)) ^ ((a ^ ~b) & 0xA0080200u); }
            static inline uint p_add8(uint a, uint b) { return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u); }
            static inline uint p_unzig10(uint z) { return (((z >> 1u) & 0x1FF7FDFFu) ^ ((z & 0x00100401u) * 0x3FFu)) | (z & 0xC0000000u); }
            static inline uint p_unzig8(uint z) { return ((z >> 1u) & 0x7F7F7F7Fu) ^ ((z & 0x01010101u) * 0xFFu); }
            static inline uint p_join10(uint z, uint m) {
                uint ez = z & 0x00300C03u;
                uint x = ((ez >> 1u) & 0x00100401u) ^ ((ez & 0x00100401u) * 3u);
                uint zq = (z >> 2u) & 0x0FF3FCFFu;
                uint q = ((zq >> 1u) & 0x07F1FC7Fu) ^ ((zq & 0x00100401u) * 0xFFu);
                uint g = (q >> 10u) & 0xFFu;
                q = (q + ((g | (g << 20u)) & m)) & 0x0FF3FCFFu;
                return p_sub10((q << 2u) | (x ^ 0x00200802u), 0x00200802u) | (z & 0xC0000000u);
            }
            static inline uint p_unfold8(uint d, uint m) { uint g = (d >> 8u) & 0xFFu; return p_add8(d, (g | (g << 16u)) & m); }
            static inline uint p_code(device const uint* payload, uint lut, uint v) {
                return payload[lut + (v & 0xFFu)] | payload[lut + 256u + ((v >> 8u) & 0xFFu)]
                    | payload[lut + 512u + ((v >> 16u) & 0xFFu)] | ((v >> 24u) << 30u);
            }
            """
            + photoKernelSource

        /// The photo kernels, in two forms that compute the same thing (measured on the Radeon Pro 570, which reads
        /// the planes from staging memory across PCIe at 5 to 9 GB/s whatever the kernel does):
        /// `retina_photo_strip`, one thread per 32 columns of a strip: down the 62 rows it turns 32 plane words into 32
        /// residual words (bit-matrix transpose), undoes zigzag and green folding, adds to the pixel above and writes
        /// the pixel (through the table of codes for rank words). Best throughput, 0.12 ms a strip, but each thread
        /// is a chain of 62 dependent steps that wait on PCIe: 2.8 ms before anything is finished, even for one strip.
        /// `retina_photo_rows` + `retina_photo_columns`: the first does transpose and unzigzag with one thread per 32
        /// columns of one row and leaves the differences in the frame buffer; the second adds down the strip, one
        /// thread per 4 columns, inside VRAM. No long chain (1 ms for one strip), but 0.27 ms a strip.
        /// `decode` takes the first form for frames of at least `photoStripThreshold` photo strips.
        /// Straight-line code: 32 named words, the 80 swaps of the transpose spelled out.
        private static let photoKernelSource: String = {
            func each(_ body: (Int) -> String) -> String { (0..<32).map(body).joined(separator: "\n") }
            var swaps = ""
            var mask: UInt32 = 0x0000_FFFF, j = 16
            while j != 0 {
                var k = 0
                while k < 32 {
                    swaps += "t = ((w\(k) >> \(j)u) ^ w\(k + j)) & 0x\(String(mask, radix: 16))u; w\(k) ^= t << \(j)u; w\(k + j) ^= t;\n"
                    k = (k + j + 1) & ~j
                }
                j >>= 1
                mask ^= mask << UInt32(j)
            }
            let stores = (0..<8).map { q in
                "dst[at4 + \(q)u] = uint4(w\(4 * q), w\(4 * q + 1), w\(4 * q + 2), w\(4 * q + 3));"
            }.joined(separator: "\n")
            func pixels(_ at: String, _ value: (Int) -> String) -> String {
                (0..<8).map { q in
                    "dst[\(at) + \(q)u] = uint4(\(value(4 * q)), \(value(4 * q + 1)), \(value(4 * q + 2)), \(value(4 * q + 3)));"
                }.joined(separator: "\n")
            }
            return """

            // Piece 0 (rows 0-1, 5 blocks = 10,240 words) coalesced GPU unpack into private VRAM `work`,
            // eliminating CPU bshuf + restore + uncached PCIe write-combined read-back in RetinaPhoto.unpack!
            kernel void retina_photo_unpack0(device const uint* payload [[buffer(0)]], device uint* work [[buffer(1)]],
                                             device const PhotoCmd* cmds [[buffer(2)]],
                                             uint2 tgid [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
                uint b = tgid.x;
                PhotoCmd c = cmds[tgid.y];
                const uint layout = c.mode & 15u;
                const uint m8 = ((c.mode & 16u) != 0u ? 0xFFu : 0u) | ((c.mode & 32u) != 0u ? 0x00FF0000u : 0u);
                const uint m10 = ((c.mode & 16u) != 0u ? 0xFFu : 0u) | ((c.mode & 32u) != 0u ? 0x0FF00000u : 0u);
                const uint wholePresent = payload[c.base + 2u * b + 1u]; // uniform across the barrier below
                device uint4* dst4 = reinterpret_cast<device uint4*>(work + c.base + b * 2048u);
                if (wholePresent == 0u) {
                    for (uint i = tid; i < 512u; i += 64u) dst4[i] = uint4(0u);
                    return;
                }
                const uint group = c.base + \(RetinaPhoto.groupTable)u + ((b * 64u + tid) / 4u) * 2u;
                uint present = payload[group + 1u];
                uint at = c.base + payload[group] + (tid & 3u);
                \(each { "uint w\($0) = 0u; if ((present & 0x\(String(UInt32(1) << UInt32($0), radix: 16))u) != 0u) { w\($0) = payload[at]; at += 4u; }" })
                uint t;
                \(swaps)
                threadgroup uint blk[64 * 33];
                const uint myBase = tid * 33u;
                if (layout == 2u) {
                    \(each { "blk[myBase + \($0)u] = p_join10(w\($0), m10);" })
                } else if (layout == 0u) {
                    \(each { "blk[myBase + \($0)u] = p_unzig10(w\($0));" })
                } else {
                    \(each { "blk[myBase + \($0)u] = p_unfold8(p_unzig8(w\($0)), m8);" })
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < 512u; i += 64u) {
                    uint wIdx = i * 4u;
                    uint g = wIdx >> 5u;
                    uint r = wIdx & 31u;
                    uint ldsAt = g * 33u + r;
                    dst4[i] = uint4(blk[ldsAt], blk[ldsAt + 1u], blk[ldsAt + 2u], blk[ldsAt + 3u]);
                }
            }
            // Row-0 horizontal prefix sum + row-1 vertical add in private VRAM `work` (1 TG of 64 threads per strip).
            kernel void retina_photo_row0(device uint* work [[buffer(0)]], device const PhotoCmd* cmds [[buffer(1)]],
                                          uint2 tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
                PhotoCmd c = cmds[tgid.y];
                const uint layout = c.mode & 15u;
                const bool ten = (layout == 0u || layout == 2u);
                const uint chunk = 80u;  // 5120 / 64
                device uint* r0 = work + c.base + tid * chunk;
                device uint* r1 = work + c.base + W + tid * chunk;
                uint acc = 0u;
                for (uint i = 0u; i < chunk; i++) {
                    acc = ten ? p_add10(acc, r0[i]) : p_add8(acc, r0[i]);
                    r0[i] = acc;
                }
                threadgroup uint sums[64];
                sums[tid] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint s = acc;
                for (uint d = 1u; d < 64u; d <<= 1u) {
                    uint p = (tid >= d) ? sums[tid - d] : 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid >= d) { s = ten ? p_add10(s, p) : p_add8(s, p); sums[tid] = s; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                uint carry = (tid > 0u) ? sums[tid - 1u] : 0u;
                for (uint i = 0u; i < chunk; i++) {
                    uint v0 = (tid > 0u) ? (ten ? p_add10(r0[i], carry) : p_add8(r0[i], carry)) : r0[i];
                    if (tid > 0u) r0[i] = v0;
                    r1[i] = ten ? p_add10(v0, r1[i]) : p_add8(v0, r1[i]);
                }
            }
            kernel void retina_photo_rows(device const uint* payload [[buffer(0)]], device uint4* dst [[buffer(1)]],
                                          device const PhotoCmd* cmds [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
                if (gid.x >= W / 32u || gid.y >= ROWS - 2u) return;
                PhotoCmd c = cmds[gid.z];
                const uint layout = c.mode & 15u;
                const uint m8 = ((c.mode & 16u) != 0u ? 0xFFu : 0u) | ((c.mode & 32u) != 0u ? 0x00FF0000u : 0u);
                const uint m10 = ((c.mode & 16u) != 0u ? 0xFFu : 0u) | ((c.mode & 32u) != 0u ? 0x0FF00000u : 0u);
                const uint k = (gid.y + 2u) * W + gid.x * 32u;
                const uint at4 = (c.strip * (W * ROWS) + k) / 4u;
                const uint table = c.base;
                const uint group = table + \(RetinaPhoto.groupTable)u + (k / \(RetinaPhoto.groupPixels)u) * 2u;
                const uint present = payload[group + 1u];
                if (present == 0u) {
                    for (uint q = 0u; q < 8u; q++) dst[at4 + q] = uint4(0u);
                    return;
                }
                uint at = c.base + payload[group] + ((k >> 5u) & 3u);
                \(each { "uint w\($0) = 0u; if ((present & 0x\(String(UInt32(1) << UInt32($0), radix: 16))u) != 0u) { w\($0) = payload[at]; at += 4u; }" })
                uint t;
                \(swaps)
                if (layout == 2u) {
                    \(each { "w\($0) = p_join10(w\($0), m10);" })
                } else if (layout == 0u) {
                    \(each { "w\($0) = p_unzig10(w\($0));" })
                } else {
                    \(each { "w\($0) = p_unfold8(p_unzig8(w\($0)), m8);" })
                }
                \(stores)
            }
            kernel void retina_photo_strip(device const uint* payload [[buffer(0)]], device uint4* dst [[buffer(1)]],
                                           device const PhotoCmd* cmds [[buffer(2)]], device const uint* codes [[buffer(3)]],
                                           device const uint* work [[buffer(4)]],
                                           uint2 gid [[thread_position_in_grid]]) {
                if (gid.x >= W / 32u) return;
                PhotoCmd c = cmds[gid.y];
                const uint layout = c.mode & 15u;
                const bool ranked = layout == 3u;
                const uint m8 = ((c.mode & 16u) != 0u ? 0xFFu : 0u) | ((c.mode & 32u) != 0u ? 0x00FF0000u : 0u);
                const uint m10 = ((c.mode & 16u) != 0u ? 0xFFu : 0u) | ((c.mode & 32u) != 0u ? 0x0FF00000u : 0u);
                const uint x0 = gid.x * 32u, out4 = (c.strip * (W * ROWS) + x0) / 4u;
                const uint table = c.base, lut = c.strip * 768u;
                \(each { "uint a\($0) = work[c.base + x0 + \($0)u];" })
                if (ranked) {
                    \(pixels("out4") { "p_code(codes, lut, a\($0))" })
                } else {
                    \(pixels("out4") { "a\($0)" })
                }
                \(each { "a\($0) = work[c.base + W + x0 + \($0)u];" })
                if (ranked) {
                    \(pixels("out4 + W / 4u") { "p_code(codes, lut, a\($0))" })
                } else {
                    \(pixels("out4 + W / 4u") { "a\($0)" })
                }
                for (uint y = 2u; y < ROWS; y++) {
                    const uint k = y * W + x0;
                    const uint group = table + \(RetinaPhoto.groupTable)u + (k / \(RetinaPhoto.groupPixels)u) * 2u;
                    const uint present = payload[group + 1u];
                    if (present != 0u) {
                        uint at = c.base + payload[group] + ((k >> 5u) & 3u);
                        \(each { "uint w\($0) = 0u; if ((present & 0x\(String(UInt32(1) << UInt32($0), radix: 16))u) != 0u) { w\($0) = payload[at]; at += 4u; }" })
                        uint t;
                        \(swaps)
                        if (layout == 2u) {
                            \(each { "a\($0) = p_add10(a\($0), p_join10(w\($0), m10));" })
                        } else if (layout == 0u) {
                            \(each { "a\($0) = p_add10(a\($0), p_unzig10(w\($0)));" })
                        } else {
                            \(each { "a\($0) = p_add8(a\($0), p_unfold8(p_unzig8(w\($0)), m8));" })
                        }
                    }
                    if (ranked) {
                        \(pixels("out4 + y * (W / 4u)") { "p_code(codes, lut, a\($0))" })
                    } else {
                        \(pixels("out4 + y * (W / 4u)") { "a\($0)" })
                    }
                }
            }
            static inline uint4 p_code4(device const uint* codes, uint lut, uint4 v) {
                return uint4(p_code(codes, lut, v.x), p_code(codes, lut, v.y), p_code(codes, lut, v.z), p_code(codes, lut, v.w));
            }
            kernel void retina_photo_columns(device const uint4* work [[buffer(0)]], device uint4* dst [[buffer(1)]],
                                             device const PhotoCmd* cmds [[buffer(2)]], device const uint* codes [[buffer(3)]],
                                             uint2 gid [[thread_position_in_grid]]) {
                if (gid.x >= W / 4u) return;
                PhotoCmd c = cmds[gid.y];
                const uint layout = c.mode & 15u;
                const bool ranked = layout == 3u, ten = layout == 0u || layout == 2u;
                const uint out = c.strip * (W * ROWS / 4u) + gid.x, in = c.base / 4u + gid.x;
                const uint lut = c.strip * 768u;
                uint4 a = work[in];
                dst[out] = ranked ? p_code4(codes, lut, a) : a;
                a = work[in + W / 4u];
                dst[out + W / 4u] = ranked ? p_code4(codes, lut, a) : a;
                for (uint y = 2u; y < ROWS; y++) {
                    const uint i = out + y * (W / 4u);
                    const uint4 d = dst[i];
                    if (ten) { a = ((a & 0x5FF7FDFFu) + (d & 0x5FF7FDFFu)) ^ ((a ^ d) & 0xA0080200u); }
                    else { a = ((a & 0x7F7F7F7Fu) + (d & 0x7F7F7F7Fu)) ^ ((a ^ d) & 0x80808080u); }
                    dst[i] = ranked ? p_code4(codes, lut, a) : a;
                }
            }
            static inline uint c_pack_px(int r, int g, int b, bool depth8) {
                uint ur = uint(clamp(r, 0, 255));
                uint ug = uint(clamp(g, 0, 255));
                uint ub = uint(clamp(b, 0, 255));
                if (depth8) return 0xFF000000u | (ur << 16u) | (ug << 8u) | ub;
                return 0xC0000000u | (((ur << 2u) | (ur >> 6u)) << 20u)
                                   | (((ug << 2u) | (ug >> 6u)) << 10u)
                                   | ((ub << 2u) | (ub >> 6u));
            }
            static inline uint c_ycocg(uint Y, uint Co, uint Cg, bool depth8) {
                int y = int(Y), co = int(Co) - 128, cg = int(Cg) - 128, t = y - cg;
                return c_pack_px(t + co, y + cg, t - co, depth8);
            }
            static inline uint2 c_pair422(uint w, bool depth8) {
                uint y0 = w & 0xFFu, y1 = (w >> 8u) & 0xFFu, co = (w >> 16u) & 0xFFu, cg = (w >> 24u) & 0xFFu;
                return uint2(c_ycocg(y0, co, cg, depth8), c_ycocg(y1, co, cg, depth8));
            }
            static inline uint4 c_quad420(uint lw, uint cw, bool depth8, bool predicted) {
                if (predicted) {
                    lw = p_add8(lw, lw << 8u);
                    lw = p_add8(lw, lw << 16u);
                    cw = p_add8(cw, cw << 16u);
                }
                uint co0 = cw & 0xFFu, cg0 = (cw >> 8u) & 0xFFu, co1 = (cw >> 16u) & 0xFFu, cg1 = (cw >> 24u) & 0xFFu;
                return uint4(c_ycocg(lw & 0xFFu, co0, cg0, depth8),
                             c_ycocg((lw >> 8u) & 0xFFu, co0, cg0, depth8),
                             c_ycocg((lw >> 16u) & 0xFFu, co1, cg1, depth8),
                             c_ycocg((lw >> 24u) & 0xFFu, co1, cg1, depth8));
            }
            struct ChromaCmd {
                uint strip;
                uint base;
                uint mode;
                uint blockCount;
                uint maskLo;
                uint maskHi;
                uint tileCount;
                uint tableOff;
            };
            // Pass 1 (all Tag 9 formats: full 4:2:2, full 4:2:0, tile-masked 4:2:2, tile-masked 4:2:0):
            // 1 TG of 64 threads = 1 block of 2048 words. All 64 lanes read 64 consecutive uints per present plane
            // (coalesced 256B PCIe bursts), transpose + unzigzag into padded bank-conflict-free LDS, and store 16B
            // coalesced uint4 bursts to private VRAM (`work`). Handles ALL blocks (including piece 0!).
            kernel void retina_chroma_unpack(device const uint* payload [[buffer(0)]],
                                             device uint* work [[buffer(1)]],
                                             device const ChromaCmd* cmds [[buffer(2)]],
                                             uint2 tgid [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
                uint b = tgid.x;
                ChromaCmd c = cmds[tgid.y];
                if (b >= c.blockCount) return;
                const uint table = c.base + c.tableOff;
                const uint present = payload[table + 2u * b + 1u];
                device uint4* dst4 = reinterpret_cast<device uint4*>(work + c.base + b * 2048u);
                if (present == 0u) {
                    for (uint i = tid; i < 512u; i += 64u) dst4[i] = uint4(0u);
                    return;
                }
                uint at = c.base + payload[table + 2u * b] + tid;
                \(each { "uint w\($0) = 0u; if ((present & 0x\(String(UInt32(1) << UInt32($0), radix: 16))u) != 0u) { w\($0) = payload[at]; at += 64u; }" })
                uint t;
                \(swaps)
                // Stride-33 padded LDS eliminates 32-way bank conflicts during transposed writeback.
                threadgroup uint blk[64 * 33];
                const uint myBase = tid * 33u;
                \(each { "blk[myBase + \($0)u] = p_unzig8(w\($0));" })
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < 512u; i += 64u) {
                    uint wIdx = i * 4u;
                    uint g = wIdx >> 5u;
                    uint r = wIdx & 31u;
                    uint ldsAt = g * 33u + r;
                    dst4[i] = uint4(blk[ldsAt], blk[ldsAt + 1u], blk[ldsAt + 2u], blk[ldsAt + 3u]);
                }
            }
            // Pass 1.5 (Full-strip row-0 horizontal prefix sum in VRAM): 1 TG of 64 threads per row
            // (1 row of 2560 words for 4:2:2; 2 rows of 1280 words for 4:2:0 luma + chroma). < 0.04 ms for 45 strips!
            kernel void retina_chroma_row0(device uint* work [[buffer(0)]],
                                           device const ChromaCmd* cmds [[buffer(1)]],
                                           uint2 tgid [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
                ChromaCmd c = cmds[tgid.y];
                if ((c.mode & 8u) != 0u) return;
                const bool is420 = (c.mode & 1u) != 0u;
                const uint rowOff = (tgid.x == 0u) ? 0u : 81920u;
                const uint chunk = is420 ? 20u : 40u;
                device uint* row = work + c.base + rowOff + tid * chunk;
                uint acc = 0u;
                for (uint i = 0u; i < chunk; i++) {
                    acc = p_add8(acc, row[i]);
                    row[i] = acc;
                }
                threadgroup uint sums[64];
                sums[tid] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint s = acc;
                for (uint d = 1u; d < 64u; d <<= 1u) {
                    uint p = (tid >= d) ? sums[tid - d] : 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid >= d) { s = p_add8(s, p); sums[tid] = s; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid > 0u) {
                    uint carry = sums[tid - 1u];
                    for (uint i = 0u; i < chunk; i++) row[i] = p_add8(row[i], carry);
                }
            }
            // Pass 2A (YCoCg 4:2:2): 40 TGs x 64 threads = 2560 coalesced threads/strip (1 thread per pixel pair).
            // Reads 100% from private VRAM `work` (zero PCIe reads in Pass 2!).
            kernel void retina_chroma422_columns(device const uint* work [[buffer(0)]],
                                                 device const uint2* prior2 [[buffer(1)]],
                                                 device uint2* dst2 [[buffer(2)]],
                                                 device const ChromaCmd* cmds [[buffer(3)]],
                                                 uint2 tgid [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
                ChromaCmd c = cmds[tgid.y];
                const bool d8 = (c.mode & 2u) != 0u;
                const uint col = tgid.x;
                const uint xPair = col * 64u + tid;
                const uint outBase = c.strip * (ROWS * 2560u) + xPair;
                if ((c.mode & 8u) == 0u) {
                    uint a = work[c.base + xPair];
                    dst2[outBase] = c_pair422(a, d8);
                    for (uint y = 1u; y < ROWS; y++) {
                        a = p_add8(a, work[c.base + y * 2560u + xPair]);
                        dst2[outBase + y * 2560u] = c_pair422(a, d8);
                    }
                    return;
                }
                const uint bit = 1u << (col & 31u);
                const bool isDirty = ((col < 32u ? c.maskLo : c.maskHi) & bit) != 0u;
                if (!isDirty) {
                    for (uint y = 0u; y < ROWS; y++) {
                        dst2[outBase + y * 2560u] = prior2[outBase + y * 2560u];
                    }
                    return;
                }
                const uint tileIdx = (col < 32u) ? popcount(c.maskLo & (bit - 1u))
                                                 : popcount(c.maskLo) + popcount(c.maskHi & (bit - 1u));
                const uint tBase = c.base + tileIdx * 4096u;
                threadgroup uint row0[64];
                uint v = work[tBase + tid];
                row0[tid] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint d = 1u; d < 64u; d <<= 1u) {
                    uint prevV = (tid >= d) ? row0[tid - d] : 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid >= d) { v = p_add8(v, prevV); row0[tid] = v; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                uint a = v;
                dst2[outBase] = c_pair422(a, d8);
                for (uint y = 1u; y < ROWS; y++) {
                    a = p_add8(a, work[tBase + y * 64u + tid]);
                    dst2[outBase + y * 2560u] = c_pair422(a, d8);
                }
            }
            // Pass 2B (YCoCg 4:2:0): 20 TGs x 64 threads = 1280 coalesced threads/strip (1 thread per 4-pixel quad,
            // 2 tiles per wave64). Reads 100% from private VRAM `work` (zero PCIe reads in Pass 2!).
            kernel void retina_chroma420_columns(device const uint* work [[buffer(0)]],
                                                 device const uint4* prior4 [[buffer(1)]],
                                                 device uint4* dst4 [[buffer(2)]],
                                                 device const ChromaCmd* cmds [[buffer(3)]],
                                                 uint2 tgid [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
                ChromaCmd c = cmds[tgid.y];
                const bool d8 = (c.mode & 2u) != 0u;
                const bool pred = (c.mode & 4u) != 0u;
                const uint xWord = tgid.x * 64u + tid;
                const uint outBase = c.strip * (ROWS * 1280u) + xWord;
                if ((c.mode & 8u) == 0u) {
                    uint cAcc = work[c.base + 81920u + xWord];
                    uint lAcc = work[c.base + xWord];
                    for (uint cy = 0u; cy < 32u; cy++) {
                        if (cy > 0u) {
                            cAcc = p_add8(cAcc, work[c.base + 81920u + cy * 1280u + xWord]);
                            lAcc = p_add8(lAcc, work[c.base + (2u * cy) * 1280u + xWord]);
                        }
                        uint y0 = cy * 2u;
                        dst4[outBase + y0 * 1280u] = c_quad420(lAcc, cAcc, d8, pred);
                        uint y1 = y0 + 1u;
                        lAcc = p_add8(lAcc, work[c.base + y1 * 1280u + xWord]);
                        dst4[outBase + y1 * 1280u] = c_quad420(lAcc, cAcc, d8, pred);
                    }
                    return;
                }
                const uint col0 = tgid.x * 2u;
                const uint col1 = col0 + 1u;
                const bool dirty0 = ((col0 < 32u ? c.maskLo : c.maskHi) & (1u << (col0 & 31u))) != 0u;
                const bool dirty1 = ((col1 < 32u ? c.maskLo : c.maskHi) & (1u << (col1 & 31u))) != 0u;
                if (!dirty0 && !dirty1) {
                    for (uint y = 0u; y < ROWS; y++) {
                        dst4[outBase + y * 1280u] = prior4[outBase + y * 1280u];
                    }
                    return;
                }
                const uint col = col0 + (tid >> 5u);
                const uint lx = tid & 31u;
                const uint bit = 1u << (col & 31u);
                const bool isDirty = ((col < 32u ? c.maskLo : c.maskHi) & bit) != 0u;
                const uint tileIdx = isDirty
                    ? ((col < 32u) ? popcount(c.maskLo & (bit - 1u))
                                   : popcount(c.maskLo) + popcount(c.maskHi & (bit - 1u)))
                    : 0u;
                const uint lBase = c.base + tileIdx * 2048u;
                const uint cBase = c.base + c.tileCount * 2048u + tileIdx * 1024u;
                threadgroup uint r0L[64];
                threadgroup uint r0C[64];
                uint lv = isDirty ? work[lBase + lx] : 0u;
                uint cv = isDirty ? work[cBase + lx] : 0u;
                r0L[tid] = lv;
                r0C[tid] = cv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint d = 1u; d < 32u; d <<= 1u) {
                    uint pL = (lx >= d) ? r0L[tid - d] : 0u;
                    uint pC = (lx >= d) ? r0C[tid - d] : 0u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lx >= d) {
                        lv = p_add8(lv, pL); r0L[tid] = lv;
                        cv = p_add8(cv, pC); r0C[tid] = cv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (!isDirty) {
                    for (uint y = 0u; y < ROWS; y++) {
                        dst4[outBase + y * 1280u] = prior4[outBase + y * 1280u];
                    }
                    return;
                }
                uint cAcc = cv, lAcc = lv;
                for (uint cy = 0u; cy < 32u; cy++) {
                    if (cy > 0u) {
                        cAcc = p_add8(cAcc, work[cBase + cy * 32u + lx]);
                        lAcc = p_add8(lAcc, work[lBase + (2u * cy) * 32u + lx]);
                    }
                    uint y0 = cy * 2u;
                    dst4[outBase + y0 * 1280u] = c_quad420(lAcc, cAcc, d8, pred);
                    uint y1 = y0 + 1u;
                    lAcc = p_add8(lAcc, work[lBase + y1 * 32u + lx]);
                    dst4[outBase + y1 * 1280u] = c_quad420(lAcc, cAcc, d8, pred);
                }
            }
            """
        }()

        public let device: MTLDevice
        public let queue: MTLCommandQueue
        /// Strip stash in VRAM (`RetinaStripCache`); nil when the viewer did not announce `retina.strip-cache.v1`.
        private let cache: MTLBuffer?
        private var cacheValid: [Bool]
        private let pipeline: MTLComputePipelineState
        private let copyPipeline: MTLComputePipelineState
        /// The photo kernels: nil when `retina.gpuPhoto` is NO (or a kernel did not build): photo strips are then
        /// decoded entirely on the CPU and uploaded like raw strips.
        private let photoPipeline: (unpack0: MTLComputePipelineState, row0: MTLComputePipelineState,
                                    strip: MTLComputePipelineState, rows: MTLComputePipelineState,
                                    columns: MTLComputePipelineState)?
        /// The chroma kernels (`RetinaChroma`, tag 9): coalesced unpack -> row0 prefix sum -> 4:2:2 / 4:2:0 columns.
        private let chromaPipeline: (unpack: MTLComputePipelineState, row0: MTLComputePipelineState,
                                     c422: MTLComputePipelineState, c420: MTLComputePipelineState)?
        /// Private VRAM work buffer for GPU photo row0 + 2-pass chroma unpack (aliases `mirror` when allocated).
        private let chromaWork: MTLBuffer?
        /// Frames with at least this many photo strips use `retina_photo_strip` (`retina.gpuPhotoStrips` to move it).
        /// On the Radeon Pro 570 the one-pass kernel wins from about 10 strips (11 strips of a video window: 3.0
        /// against 3.2 ms; 12 full strips: 3.3 against 3.8) and loses below (6 strips: 2.8 against 2.5).
        static let photoStripThreshold: Int = {
            let v = UserDefaults.standard.integer(forKey: "retina.gpuPhotoStrips")
            return v > 0 ? v : 10
        }()
        /// Tables of codes of the frame's rank-word strips in VRAM (768 words per strip), read once per pixel field.
        private let photoCodes: MTLBuffer?
        static let photoKernel = UserDefaults.standard.object(forKey: "retina.gpuPhoto") == nil
            || UserDefaults.standard.bool(forKey: "retina.gpuPhoto")
        /// Chunked LZ4 path (`retina.gpu-lz4.v1`): pipelines and the VRAM copy of the frame's compressed bytes.
        private let lz4Pipeline: MTLComputePipelineState?, horizontalPipeline: MTLComputePipelineState?
        private let compressed: MTLBuffer?
        /// VRAM mirror of the staging layout for kernel inputs (motion/temporal residuals): copied by DMA, so the
        /// reconstruct kernel does not read system memory over PCIe (`retina.gpuMirror` NO for the A/B).
        private let mirror: MTLBuffer?
        static let mirrorPayload = UserDefaults.standard.object(forKey: "retina.gpuMirror") == nil
            || UserDefaults.standard.bool(forKey: "retina.gpuMirror")
        /// `retina.gpuCopyKernel` NO moves carry/REUSE/STASH strips with the blit engine instead (A/B).
        static let copyKernel = UserDefaults.standard.object(forKey: "retina.gpuCopyKernel") == nil
            || UserDefaults.standard.bool(forKey: "retina.gpuCopyKernel")
        /// `decode` takes Tag 10 (bit-plane motion records with an optional split seam) and, with a strip stash,
        /// Tag 11 (row-phase reuse): what a viewer announces `retina.motion-v2.v1` for. It does not depend on the
        /// device: where the plane kernel is missing (`retina.gpuPhoto` NO) the residual blocks are decoded on the CPU.
        public static let supportsMotionV2 = true
        /// The two alternative paths, switchable per decoder so tests cover both (the defaults follow the settings).
        var copyKernelEnabled = RetinaGPUDecoder.copyKernel
        var motionPlanesOnCPU = false
        var useChromaKernels = true
        private let frames: [MTLBuffer]
        private let probes: [MTLBuffer]?
        private let staging: [Staging]
        private let gate: Gate
        private var stagingIndex = 0, current = 0, lastTarget = 0
        private var staleMasks: [UInt64]
        private var next: UInt64 = 0
        public private(set) var lastDecodeMilliseconds = 0.0
        /// Diagnostics: the command buffers of the last frame with their commit times (CACurrentMediaTime clock).
        public private(set) var lastBatches = [(command: MTLCommandBuffer, committed: Double, inflated: Double)]()

        /// Frames carry 8-bit BGRA words (the codec itself is depth-agnostic).
        public let depth8: Bool
        public init?(device: MTLDevice, queue: MTLCommandQueue, cacheSlots: Int = 0, chunks: Bool = false,
                     depth8: Bool = false) {
            self.depth8 = depth8
            self.device = device
            self.queue = queue
            if cacheSlots > 0 {
                guard cacheSlots <= Int(UInt16.max),
                      let buffer = device.makeBuffer(length: cacheSlots * F.stripBytes, options: .storageModePrivate)
                else { return nil }
                cache = buffer
                cacheValid = [Bool](repeating: false, count: cacheSlots)
                // Touch the stash once now, so its VRAM is committed before the first desktop switch needs it.
                if let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() {
                    blit.fill(buffer: buffer, range: 0..<buffer.length, value: 0)
                    blit.endEncoding()
                    command.commit()
                }
            } else {
                cache = nil
                cacheValid = []
            }
            // The kernel hard-codes the strip geometry.
            guard F.width == 5120, F.rows == 64, F.pitch == F.width * 4, F.width / 128 <= 64,
                  let library = try? device.makeLibrary(source: Self.source, options: nil),
                  let function = library.makeFunction(name: "retina_reconstruct"),
                  let pipeline = try? device.makeComputePipelineState(function: function),
                  let copyFunction = library.makeFunction(name: "retina_copy"),
                  let copyPipeline = try? device.makeComputePipelineState(function: copyFunction)
            else { return nil }
            // Three private VRAM reference buffers (177 MB total): lets the presenter hold up to 2 VSync-paced
            // decoded frames in its FIFO queue while frame n+2 decodes without stalling TCP ACKs.
            let refBuffers = (0..<3).compactMap { _ in device.makeBuffer(length: F.pitch * F.height, options: .storageModePrivate) }
            guard refBuffers.count == 3 else { return nil }
            // Two slots: LZ4 of frame n can run while frame n-1's upload is still on the GPU (118 MB shared).
            let slots = (0..<2).compactMap { _ in Staging(device: device) }
            guard slots.count == 2 else { return nil }
            self.pipeline = pipeline
            self.copyPipeline = copyPipeline
            // One private buffer mirrors the staging layout: residual regions, photo/chroma unpack scratch, and compressed chunks never overlap.
            let mirrorBuffer = Self.mirrorPayload
                ? device.makeBuffer(length: slots[0].payload.length, options: .storageModePrivate) : nil
            mirror = mirrorBuffer
            let workBuf = Self.photoKernel
                ? (mirrorBuffer ?? device.makeBuffer(length: slots[0].payload.length, options: .storageModePrivate))
                : nil
            if Self.photoKernel, RetinaPhoto.regionBytes <= Self.jobBytes, workBuf != nil,
               let unpack0 = library.makeFunction(name: "retina_photo_unpack0").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               unpack0.maxTotalThreadsPerThreadgroup >= 64,
               let row0 = library.makeFunction(name: "retina_photo_row0").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               row0.maxTotalThreadsPerThreadgroup >= 64,
               let strip = library.makeFunction(name: "retina_photo_strip").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               strip.maxTotalThreadsPerThreadgroup >= 32,
               let rows = library.makeFunction(name: "retina_photo_rows").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               let columns = library.makeFunction(name: "retina_photo_columns").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               rows.maxTotalThreadsPerThreadgroup >= 64, columns.maxTotalThreadsPerThreadgroup >= 64,
               let codes = device.makeBuffer(length: F.count * RetinaPhoto.lutWords * 4, options: .storageModePrivate) {
                photoPipeline = (unpack0, row0, strip, rows, columns)
                photoCodes = codes
            } else {
                photoPipeline = nil
                photoCodes = nil
            }
            if Self.photoKernel,
               RetinaChroma.region422Bytes <= Self.jobBytes, RetinaChroma.region420Bytes <= Self.jobBytes,
               RetinaChroma.regionMaskedBytes <= Self.jobBytes,
               let unpack = library.makeFunction(name: "retina_chroma_unpack").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               unpack.maxTotalThreadsPerThreadgroup >= 64,
               let row0 = library.makeFunction(name: "retina_chroma_row0").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               row0.maxTotalThreadsPerThreadgroup >= 64,
               let c422 = library.makeFunction(name: "retina_chroma422_columns").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               c422.maxTotalThreadsPerThreadgroup >= 64,
               let c420 = library.makeFunction(name: "retina_chroma420_columns").flatMap({ try? device.makeComputePipelineState(function: $0) }),
               c420.maxTotalThreadsPerThreadgroup >= 64,
               let workBuf {
                chromaPipeline = (unpack, row0, c422, c420)
                chromaWork = workBuf
            } else {
                chromaPipeline = nil
                chromaWork = workBuf
            }
            if chunks {
                guard let chunkLibrary = try? device.makeLibrary(source: Self.chunkSource, options: nil),
                      let lz4 = chunkLibrary.makeFunction(name: "lz4_decode_chunks"),
                      let horizontal = chunkLibrary.makeFunction(name: "horiz_unfilter_chunks"),
                      let lz4State = try? device.makeComputePipelineState(function: lz4),
                      let horizontalState = try? device.makeComputePipelineState(function: horizontal),
                      horizontalState.maxTotalThreadsPerThreadgroup >= 256,
                      let buffer = mirrorBuffer ?? device.makeBuffer(length: slots[0].payload.length, options: .storageModePrivate)
                else { return nil }
                lz4Pipeline = lz4State
                horizontalPipeline = horizontalState
                compressed = buffer
            } else {
                lz4Pipeline = nil
                horizontalPipeline = nil
                compressed = nil
            }
            frames = refBuffers
            staleMasks = [UInt64](repeating: F.fullMask, count: refBuffers.count)
            staging = slots
            gate = Gate(slots: slots.count, refCount: refBuffers.count)
            if RetinaProbe.enabled {
                let probeBytes = 32 * RetinaProbe.block * 4
                probes = (0..<refBuffers.count).compactMap { _ in device.makeBuffer(length: probeBytes, options: .storageModeShared) }
            } else {
                probes = nil
            }
        }

        /// The TLS reader can expand photo records as they arrive. Each writes to a disjoint range
        /// in one spare Metal buffer. Once complete, the buffer takes a slot in the normal GPU ring.
        final class IncomingPhotoPlanes: @unchecked Sendable {
            private let buffer: MTLBuffer
            private let owner: RetinaGPUDecoder
            private let mask: UInt64
            private var lengths = [Int](repeating: 0, count: F.count)
            private let work = DispatchGroup()
            private let lengthLock = NSLock()
            private var transferred = false

            fileprivate init(owner: RetinaGPUDecoder, buffer: MTLBuffer, mask: UInt64) {
                self.owner = owner
                self.buffer = buffer
                self.mask = mask
            }

            // The connection queue submits each record once in wire order. Adjacent records use different workers and write
            // disjoint regions. finish() joins only the jobs belonging to this frame.
            func append(_ strip: Data, at ordinal: Int) {
                guard (0..<F.count).contains(ordinal), Self.eligible(strip) else { return }
                let worker = owner.incomingWorkers[ordinal % owner.incomingWorkers.count]
                worker.async(group: work) {
                    let destination = self.buffer.contents() + ordinal * RetinaGPUDecoder.jobBytes
                    let length = strip.withUnsafeBytes { RetinaPhoto.unpack($0, region: destination) } ?? 0
                    self.lengthLock.lock()
                    self.lengths[ordinal] = length
                    self.lengthLock.unlock()
                }
            }

            fileprivate static func eligible(_ strip: Data) -> Bool {
                strip.count >= 32 << 10 && strip.count < F.stripBytes && strip.first == RetinaPhoto.tag
            }

            fileprivate func finish(for mask: UInt64, replacing payload: inout MTLBuffer) -> [Int] {
                guard self.mask == mask else { return [] }
                work.wait()
                let retired = payload
                payload = buffer
                transferred = true
                owner.recycleIncoming(retired)
                return lengths
            }

            deinit {
                if !transferred { owner.recycleIncoming(buffer) }
            }
        }

        private let incomingWorkers = (0..<2).map {
            DispatchQueue(label: "net.dualscreen.retina.photoPlanes.\($0)", qos: .userInitiated)
        }
        private let incomingLock = NSLock()
        private var sparePayload: MTLBuffer?
        private var spareAllocated = false

        private func recycleIncoming(_ buffer: MTLBuffer) {
            incomingLock.lock()
            sparePayload = buffer
            incomingLock.unlock()
        }

        func incomingPhotoPlanes(for first: Data, mask: UInt64) -> IncomingPhotoPlanes? {
            guard photoPipeline != nil, !Self.managedStaging, mask.nonzeroBitCount >= Self.batchThreshold,
                  IncomingPhotoPlanes.eligible(first) else { return nil }
            incomingLock.lock()
            defer { incomingLock.unlock() }
            if let sparePayload {
                self.sparePayload = nil
                return IncomingPhotoPlanes(owner: self, buffer: sparePayload, mask: mask)
            }
            // A frame can still own the spare. In that case use the regular decode instead of waiting.
            guard !spareAllocated, let buffer = device.makeBuffer(length: Self.jobBytes * F.count,
                                                                   options: .storageModeShared) else { return nil }
            spareAllocated = true
            return IncomingPhotoPlanes(owner: self, buffer: buffer, mask: mask)
        }

        private enum Kind {
            case raw, plain, horizontal, temporal, motion, photo, planes, chromaCPU, chromaDirtyCPU, chromaPlanes
            /// Tag 10 residual blocks: as bit planes for `retina_chroma_unpack`, or decoded on the CPU.
            case motionPlanes, motionWords
        }
        private struct Job {
            let strip: Int; let data: Data; let kind: Kind; let offset: Int; let expected: Int
            /// Residual blocks of a Tag 10 record (`motionPlanes`, `motionWords`).
            var blocks = 0
        }
        /// Frames with at least `batchThreshold` CPU jobs are split into `batchCount` command buffers
        /// (`defaults write <app> retina.gpuBatches -int 1` turns batching off).
        static let batchOverride = UserDefaults.standard.integer(forKey: "retina.gpuBatches")
        static let batchCount = batchOverride > 0 ? min(8, batchOverride) : 4
        static let batchThreshold = 16
        /// Command buffers for a frame of `jobs` strips. A frame decoded by the one-pass photo kernel pays that
        /// kernel's fixed 62-step chain once per batch, so it gets one batch per 15 strips, at most 3: a video in a
        /// window (17 strips) took 6.0 ms in 4 batches and 4.1 ms in one, 23 to 29 strips 6.1 to 6.4 ms in 4 and 4.6
        /// to 5.1 ms in 2; a full frame is the same in 3 as in 4 (7.6 ms).
        static func batches(jobs: Int, onePassPhoto: Bool) -> Int {
            if batchOverride > 0 { return jobs >= batchThreshold ? batchCount : 1 }
            if onePassPhoto { return max(1, min(3, (jobs + 7) / 15)) }
            return jobs >= batchThreshold ? batchCount : 1
        }
        static let workerCap: Int = {
            let v = UserDefaults.standard.integer(forKey: "retina.gpuWorkers")
            return v > 0 ? v : 4
        }()
        /// Staging in managed memory (VRAM copy synced with didModifyRange) instead of shared (GPU reads over PCIe).
        static let managedStaging = UserDefaults.standard.bool(forKey: "retina.gpuManaged")

        /// LZ4 (and the horizontal prefix sum), or the photo codec, of `jobs[range]` straight into the shared staging
        /// buffer, 4 workers.
        /// `used[job]` receives the bytes a `.planes` job wrote (its region for the photo kernel).
        private static func inflate(jobs: [Job], range: Range<Int>, into base: UnsafeMutableRawPointer,
                                    used: UnsafeMutablePointer<Int>, incoming: [Int], mask: UInt64) throws {
            guard !range.isEmpty else { return }
            let workers = max(1, min(ProcessInfo.processInfo.activeProcessorCount, range.count, Self.workerCap))
            let failure = NSLock()
            var failed = false
            DispatchQueue.concurrentPerform(iterations: workers) { worker in
                for index in stride(from: range.lowerBound + worker, to: range.upperBound, by: workers) {
                    let job = jobs[index], out = base + job.offset
                    if !incoming.isEmpty, job.kind == .planes {
                        let ordinal = (mask & ((1 << UInt64(job.strip)) - 1)).nonzeroBitCount
                        // Other codecs use variable-size staging regions. A mixed frame may put
                        // this job at a different offset. In that case expand it normally.
                        if job.offset == ordinal * Self.jobBytes, incoming[ordinal] > 0 {
                            used[index] = incoming[ordinal]
                            continue
                        }
                    }
                    let ok = job.data.withUnsafeBytes { raw -> Bool in
                        let input = raw.bindMemory(to: UInt8.self).baseAddress!
                        switch job.kind {
                        case .raw:
                            memcpy(out, input, F.stripBytes)
                            return true
                        case .motion:
                            return compression_decode_buffer(out.assumingMemoryBound(to: UInt8.self), job.expected + 1,
                                                             input + 21, raw.count - 21, nil, COMPRESSION_LZ4) == job.expected
                        case .motionPlanes:
                            guard let bytes = RetinaMotion.unpackV2(raw, blocks: job.blocks, region: out) else { return false }
                            used[index] = bytes
                            return true
                        case .motionWords:
                            return RetinaMotion.differencesV2(raw, blocks: job.blocks, words: out)
                        case .photo:
                            return RetinaPhoto.decode(raw, dst: out, writeOnly: true)
                        case .planes:
                            guard let bytes = RetinaPhoto.unpack(raw, region: out) else { return false }
                            used[index] = bytes
                            return true
                        case .chromaDirtyCPU:
                            return RetinaChroma.decodeDirtyTiles(raw, dst: out)
                        case .chromaCPU:
                            return RetinaChroma.decode(raw, dst: out)
                        case .chromaPlanes:
                            guard let bytes = RetinaChroma.unpack(raw, region: out) else { return false }
                            used[index] = bytes
                            return true
                        case .plain, .horizontal, .temporal:
                            guard compression_decode_buffer(out.assumingMemoryBound(to: UInt8.self), job.expected + 1,
                                                            input + 1, raw.count - 1, nil, COMPRESSION_LZ4) == job.expected
                            else { return false }
                            if job.kind == .horizontal {
                                // StripFilter.apply(decoding:): the left predictor runs on through row ends.
                                var left = SIMD4<UInt32>.zero
                                for at in Swift.stride(from: 0, to: F.stripBytes, by: 16) {
                                    left &+= out.loadUnaligned(fromByteOffset: at, as: SIMD4<UInt32>.self)
                                    out.storeBytes(of: left, toByteOffset: at, as: SIMD4<UInt32>.self)
                                }
                            }
                            return true
                        }
                    }
                    if !ok {
                        failure.lock(); failed = true; failure.unlock()
                        return
                    }
                }
            }
            if failed { throw VideoError.invalidFrame }
        }

        /// Wake and fail any decode waiting for a pin or a staging slot (call when the viewer stops).
        public func cancel() { gate.cancel() }

        public func decode(_ frame: RetinaFrame) throws -> RetinaGPUFrame {
            try decode(frame, incoming: nil)
        }

        func decode(_ frame: RetinaFrame, incoming: IncomingPhotoPlanes?) throws -> RetinaGPUFrame {
            let start = DispatchTime.now().uptimeNanoseconds
            guard frame.number == next, next > 0 || frame.mask == F.fullMask else { throw VideoError.invalidFrame }
            // Every upload and kernel command names the CPU job that fills its staging bytes (-1: none needed).
            var jobs = [Job](), uploads = [(strip: Int, offset: Int, job: Int)](), commands = [Command](), commandJob = [Int]()
            var partialUploads = [Int: UInt64]()
            var photoCommands = [PhotoCommand](), photoJob = [Int]()
            var chroma422Commands = [ChromaCommand](), chroma422Job = [Int]()
            var chroma420Commands = [ChromaCommand](), chroma420Job = [Int]()
            var offset = 0
            let columns = F.width / 128, valid: UInt64 = (1 << UInt64(F.width / 128)) - 1
            var records = frame.strips.makeIterator()
            var reuses = [(strip: Int, slot: Int)](), stashes = [(strip: Int, slot: Int)]()
            var phases = [(strip: Int, rA: Int, slotA: Int, slotB: Int)]()
            // Tag 10 strips, apart from Tag 4's: their residuals are unpacked by a kernel into another buffer.
            var v2Commands = [Command](), v2Job = [Int]()
            let planesOnGPU = chromaPipeline != nil && chromaWork != nil && !motionPlanesOnCPU
            var chunked = [(strip: Int, data: Data, filter: UInt8, chunks: [(offset: Int, size: Int)])]()
            var stashed = Set<Int>(), reused = Set<Int>()
            for i in 0..<F.count where frame.mask & (1 << UInt64(i)) != 0 {
                guard var strip = records.next(), (1...F.stripBytes).contains(strip.count) else {
                    throw VideoError.invalidFrame
                }
                if strip.count < F.stripBytes, strip[strip.startIndex] == RetinaStripCache.stashTag {
                    guard cache != nil, next > 0, strip.count >= 4 else { throw VideoError.invalidFrame }
                    let slot = strip.withUnsafeBytes { RetinaStripCache.slot($0) }
                    guard slot < cacheValid.count, stashed.insert(slot).inserted else { throw VideoError.invalidFrame }
                    strip = strip.dropFirst(3)
                    guard strip[strip.startIndex] != RetinaStripCache.stashTag else { throw VideoError.invalidFrame }
                    stashes.append((i, slot))
                }
                if strip.count < F.stripBytes, strip[strip.startIndex] == RetinaStripCache.reuseTag {
                    guard cache != nil, strip.count == 3 else { throw VideoError.invalidFrame }
                    let slot = strip.withUnsafeBytes { RetinaStripCache.slot($0) }
                    guard slot < cacheValid.count, cacheValid[slot] else { throw VideoError.invalidFrame }
                    reused.insert(slot)
                    reuses.append((i, slot))
                    continue
                }
                if strip.count < F.stripBytes, strip[strip.startIndex] == RetinaStripCache.phaseReuseTag {
                    // Same acceptance rules as RetinaDecoder (a slot stashed by this frame is refused below).
                    guard cache != nil, let p = strip.withUnsafeBytes({ RetinaStripCache.parsePhaseReuse($0) }),
                          p.slotA < cacheValid.count, p.slotB < cacheValid.count, cacheValid[p.slotA], cacheValid[p.slotB]
                    else { throw VideoError.invalidFrame }
                    reused.insert(p.slotA)
                    reused.insert(p.slotB)
                    phases.append((i, p.rA, p.slotA, p.slotB))
                    continue
                }
                if strip.count < F.stripBytes, strip[strip.startIndex] == RetinaChunked.tag {
                    guard compressed != nil else { throw VideoError.invalidFrame }
                    let parsed = try strip.withUnsafeBytes { try RetinaChunked.parse($0) }
                    guard parsed.filter != 3 || next > 0 else { throw VideoError.invalidFrame }
                    chunked.append((i, strip, parsed.filter, parsed.chunks))
                    continue
                }
                if strip.count == F.stripBytes {
                    uploads.append((i, offset, jobs.count))
                    jobs.append(Job(strip: i, data: strip, kind: .raw, offset: offset, expected: F.stripBytes))
                    offset += F.stripBytes + 256
                    continue
                }
                let tag = strip[strip.startIndex]
                if tag == RetinaMotion.tag {
                    guard next > 0, strip.count >= 21 else { throw VideoError.invalidFrame }
                    let (dx, dy, moved, dirty) = strip.withUnsafeBytes { b in
                        (Int(Int16(bigEndian: b.loadUnaligned(fromByteOffset: 1, as: Int16.self))),
                         Int(Int16(bigEndian: b.loadUnaligned(fromByteOffset: 3, as: Int16.self))),
                         UInt64(bigEndian: b.loadUnaligned(fromByteOffset: 5, as: UInt64.self)),
                         UInt64(bigEndian: b.loadUnaligned(fromByteOffset: 13, as: UInt64.self)))
                    }
                    let top = i * F.rows
                    // Same acceptance rules as RetinaMotion.decode.
                    guard (moved | dirty) & ~valid == 0, abs(dx) <= 128, abs(dy) <= 128, dx == 0 || dy == 0,
                          (dx == 0 && dy == 0) == (moved == 0), top + dy >= 0, top + dy + F.rows <= F.height,
                          dx >= 0 || moved & 1 == 0, dx <= 0 || moved & (1 << UInt64(columns - 1)) == 0
                    else { throw VideoError.invalidFrame }
                    let bytes = dirty.nonzeroBitCount * 128 * 4 * F.rows
                    guard bytes == 0 ? strip.count == 21 : strip.count > 21 else { throw VideoError.invalidFrame }
                    commands.append(Command(strip: UInt32(i), mode: 0, dx: Int32(dx), dy: Int32(dy),
                                            movedLo: UInt32(truncatingIfNeeded: moved), movedHi: UInt32(truncatingIfNeeded: moved >> 32),
                                            dirtyLo: UInt32(truncatingIfNeeded: dirty), dirtyHi: UInt32(truncatingIfNeeded: dirty >> 32),
                                            payload: UInt32(offset / 4), pad: 0))
                    commandJob.append(bytes > 0 ? jobs.count : -1)
                    if bytes > 0 {
                        jobs.append(Job(strip: i, data: strip, kind: .motion, offset: offset, expected: bytes))
                        offset += bytes + 256
                    }
                    continue
                }
                if tag == RetinaMotion.v2Tag {
                    guard next > 0, let h = strip.withUnsafeBytes({ RetinaMotion.fieldsV2($0, index: i) })
                    else { throw VideoError.invalidFrame }
                    v2Commands.append(Command(strip: UInt32(i), mode: 2, dx: Int32(h.dx), dy: Int32(h.dy),
                                              movedLo: UInt32(truncatingIfNeeded: h.moved), movedHi: UInt32(truncatingIfNeeded: h.moved >> 32),
                                              dirtyLo: UInt32(truncatingIfNeeded: h.dirty), dirtyHi: UInt32(truncatingIfNeeded: h.dirty >> 32),
                                              payload: UInt32(offset / 4), pad: UInt32(h.splitInfo)))
                    v2Job.append(h.blocks > 0 ? jobs.count : -1)
                    if h.blocks > 0 {
                        // Either way the differences end up as `blocks` * 2048 words at this offset of the buffer the
                        // kernel reads: 128 x 64 words per dirty tile, the layout of Tag 4's residuals.
                        let words = h.blocks * RetinaMotion.blockWords * 4
                        let bytes = planesOnGPU ? RetinaMotion.regionBytesV2(blocks: h.blocks) : words
                        jobs.append(Job(strip: i, data: strip, kind: planesOnGPU ? .motionPlanes : .motionWords, offset: offset,
                                        expected: bytes, blocks: h.blocks))
                        offset += (bytes + 511) & ~255
                    }
                    continue
                }
                // Anything else (a tag this decoder does not know) is refused before any work is committed.
                guard strip.count > 1,
                      tag == 1 || tag == 2 || (tag == 3 && next > 0) || tag == RetinaPhoto.tag || tag == RetinaChroma.tag
                else { throw VideoError.invalidFrame }
                if tag == RetinaChroma.tag {
                    let mode = strip[strip.startIndex + 1]
                    guard RetinaChroma.supportsMode(mode) else { throw VideoError.invalidFrame }
                    let is420 = (mode & 1) != 0
                    let isMasked = (mode & RetinaChroma.tileMaskedBit) != 0
                    if useChromaKernels && chromaPipeline != nil {
                        let cmd: ChromaCommand
                        let expected: Int
                        if isMasked {
                            guard next > 0, let h = strip.withUnsafeBytes({ RetinaChroma.parseMaskedHeader($0) }) else {
                                throw VideoError.invalidFrame
                            }
                            cmd = ChromaCommand(strip: UInt32(i), base: UInt32(offset / 4), mode: UInt32(mode),
                                                blockCount: UInt32(h.blockCount), maskLo: h.maskLo, maskHi: h.maskHi,
                                                tileCount: UInt32(h.tileCount), tableOff: UInt32(RetinaChroma.regionMaskedTable))
                            expected = RetinaChroma.regionMaskedBytes
                        } else if is420 {
                            cmd = ChromaCommand(strip: UInt32(i), base: UInt32(offset / 4), mode: UInt32(mode),
                                                blockCount: UInt32(RetinaChroma.blocks420), maskLo: 0xFFFF_FFFF, maskHi: 0xFF,
                                                tileCount: 40, tableOff: UInt32(RetinaChroma.region420Table))
                            expected = RetinaChroma.region420Bytes
                        } else {
                            cmd = ChromaCommand(strip: UInt32(i), base: UInt32(offset / 4), mode: UInt32(mode),
                                                blockCount: UInt32(RetinaChroma.blocks422), maskLo: 0xFFFF_FFFF, maskHi: 0xFF,
                                                tileCount: 40, tableOff: UInt32(RetinaChroma.region422Table))
                            expected = RetinaChroma.region422Bytes
                        }
                        if is420 {
                            chroma420Commands.append(cmd)
                            chroma420Job.append(jobs.count)
                        } else {
                            chroma422Commands.append(cmd)
                            chroma422Job.append(jobs.count)
                        }
                        jobs.append(Job(strip: i, data: strip, kind: .chromaPlanes, offset: offset, expected: expected))
                        offset += Self.jobBytes
                    } else {
                        if isMasked {
                            guard next > 0, let header = strip.withUnsafeBytes({ RetinaChroma.parseMaskedHeader($0) })
                            else { throw VideoError.invalidFrame }
                            partialUploads[jobs.count] = UInt64(header.maskLo) | UInt64(header.maskHi) << 32
                        }
                        uploads.append((i, offset, jobs.count))
                        jobs.append(Job(strip: i, data: strip, kind: isMasked ? .chromaDirtyCPU : .chromaCPU,
                                        offset: offset, expected: F.stripBytes))
                        offset += F.stripBytes + 256
                    }
                    continue
                }
                let kind: Kind = tag == 1 ? .plain : tag == 2 ? .horizontal : tag == 3 ? .temporal : .photo
                if kind == .photo, photoPipeline != nil {
                    photoCommands.append(PhotoCommand(strip: UInt32(i), base: UInt32(offset / 4),
                                                      mode: UInt32(strip[strip.startIndex + 1]), pad: 0))
                    photoJob.append(jobs.count)
                    jobs.append(Job(strip: i, data: strip, kind: .planes, offset: offset, expected: RetinaPhoto.regionBytes))
                    offset += Self.jobBytes
                    continue
                }
                if kind == .temporal {
                    commands.append(Command(strip: UInt32(i), mode: 1, dx: 0, dy: 0, movedLo: 0, movedHi: 0,
                                            dirtyLo: 0, dirtyHi: 0, payload: UInt32(offset / 4), pad: 0))
                    commandJob.append(jobs.count)
                } else {
                    uploads.append((i, offset, jobs.count))
                }
                jobs.append(Job(strip: i, data: strip, kind: kind, offset: offset, expected: F.stripBytes))
                offset += F.stripBytes + 256
            }

            guard stashed.isDisjoint(with: reused) else { throw VideoError.invalidFrame }
            // Chunked strips: their records go to staging after the CPU jobs' regions, cross PCIe compressed (one blit
            // into VRAM) and are decoded there; heaviest chunks are dispatched first so they do not finish last.
            let compressedStart = (offset + 255) & ~255
            var cursor = compressedStart
            var descs = [ChunkDesc](), horizontalDescs = [ChunkDesc](), temporalCommands = [Command]()
            var chunkedCopies = [(offset: Int, data: Data)]()
            for c in chunked {
                let base = cursor
                chunkedCopies.append((base, c.data))
                cursor += (c.data.count + 15) & ~15
                for (k, chunk) in c.chunks.enumerated() {
                    let d = ChunkDesc(srcOffset: UInt32(base + chunk.offset), srcSize: UInt32(chunk.size),
                                      dstOffset: UInt32(c.strip * F.stripBytes + k * RetinaChunked.chunkBytes),
                                      dstSize: UInt32(RetinaChunked.chunkBytes),
                                      flags: chunk.size == RetinaChunked.chunkBytes ? 1 : 0,
                                      filter: c.filter == 2 ? 1 : c.filter == 3 ? 2 : 0)
                    descs.append(d)
                    if c.filter == 2 { horizontalDescs.append(d) }
                }
                if c.filter == 3 {
                    // Temporal: decoded residual sits in dst; the reconstruct kernel adds prior in place (payload = dst).
                    temporalCommands.append(Command(strip: UInt32(c.strip), mode: 1, dx: 0, dy: 0, movedLo: 0, movedHi: 0,
                                                    dirtyLo: 0, dirtyHi: 0, payload: UInt32(c.strip * F.stripBytes / 4), pad: 0))
                }
            }
            guard cursor <= staging[0].payload.length, descs.count <= Self.maxChunks else { throw VideoError.invalidFrame }
            descs.sort { $0.srcSize > $1.srcSize }
            try gate.check()
            try gate.takeSlot()
            // Slots are reused in commit order; command buffers on one queue complete in that order too.
            let slot = staging[stagingIndex]
            let lengths = incoming?.finish(for: frame.mask, replacing: &slot.payload) ?? []
            let target = current, source = lastTarget
            let dst = frames[target], prior = frames[source]
            var pinned = false, finished = false
            var last: MTLCommandBuffer?
            defer {
                if !finished {
                    // Part of the frame may already be on the GPU: let it drain before the slot is reused, and refuse
                    // later frames (the reference chain is now incomplete; the viewer reconnects from a full frame).
                    if let last {
                        last.waitUntilCompleted()
                        gate.fault()
                    }
                    if pinned { gate.unpin(target) }
                    gate.returnSlot()
                }
            }

            // Big frames go in batches: the GPU copies batch k over PCIe while the CPU decompresses batch k+1. Within a
            // frame every strip of dst is written by exactly one job (carry, upload or kernel), so batches are
            // independent; they share dst, so Metal still runs them in order on the queue.
            let onePassPhoto = photoPipeline != nil && photoCommands.count >= Self.photoStripThreshold
            let batches = Self.batches(jobs: jobs.count, onePassPhoto: onePassPhoto)
            let base = slot.payload.contents()
            let used = UnsafeMutablePointer<Int>.allocate(capacity: max(1, jobs.count))
            defer { used.deallocate() }
            let gate = self.gate
            var commandOffset = 0  // bytes into slot.commands; every batch's slice starts 256-byte aligned
            lastBatches.removeAll(keepingCapacity: true)
            for batch in 0..<batches {
                let range = (batch * jobs.count / batches)..<((batch + 1) * jobs.count / batches)
                try Self.inflate(jobs: jobs, range: range, into: base, used: used, incoming: lengths, mask: frame.mask)
                if Self.managedStaging, !range.isEmpty {
                    let lo = jobs[range.lowerBound].offset
                    let hi = jobs[range.upperBound - 1].offset + jobs[range.upperBound - 1].expected
                    slot.payload.didModifyRange(lo..<hi)
                }
                let inflated = Double(DispatchTime.now().uptimeNanoseconds) / 1e9

                if !pinned {
                    // The target buffer holds frame n-2 and may still be shown: wait for its consumer to let go.
                    try gate.pin(target)
                    pinned = true
                }
                guard let command = queue.makeCommandBuffer() else { throw VideoError.invalidFrame }
                let carry: UInt64 = batch == 0 && next > 0 ? staleMasks[target] & ~frame.mask : 0
                let batchUploads = uploads.filter { range.contains($0.job) }
                let batchCommandIndices = commands.indices.filter {
                    range.contains(commandJob[$0]) || (batch == 0 && commandJob[$0] < 0)
                }
                let batchCommands = batchCommandIndices.map { commands[$0] }
                let batchCommandJobs = batchCommandIndices.map { commandJob[$0] }.filter { $0 >= 0 }
                let batchV2Indices = v2Commands.indices.filter { range.contains(v2Job[$0]) || (batch == 0 && v2Job[$0] < 0) }
                let batchV2 = batchV2Indices.map { v2Commands[$0] }
                let batchV2Jobs = batchV2Indices.map { v2Job[$0] }.filter { $0 >= 0 }
                let batchPhoto = photoCommands.indices.filter { range.contains(photoJob[$0]) }
                let batchChroma422 = chroma422Commands.indices.filter { range.contains(chroma422Job[$0]) }
                let batchChroma420 = chroma420Commands.indices.filter { range.contains(chroma420Job[$0]) }
                // Whole-strip VRAM copies of batch 0: carry (prior -> dst), REUSE (stash -> dst), STASH (prior -> stash).
                // Disjoint targets: carry and REUSE strips are not uploaded or reconstructed; stash slots differ.
                var copies = [Copy]()
                if batch == 0 {
                    for i in 0..<F.count where carry & (1 << UInt64(i)) != 0 {
                        copies.append(Copy(source: 0, sourceIndex: UInt32(i), target: 1, targetIndex: UInt32(i)))
                    }
                    for r in reuses { copies.append(Copy(source: 2, sourceIndex: UInt32(r.slot), target: 1, targetIndex: UInt32(r.strip))) }
                    if copyKernelEnabled {
                        for p in phases {
                            copies.append(Copy(source: 3 | UInt32(p.rA) << 8, sourceIndex: UInt32(p.slotA) | UInt32(p.slotB) << 16,
                                               target: 1, targetIndex: UInt32(p.strip)))
                        }
                    }
                    for s in stashes { copies.append(Copy(source: 0, sourceIndex: UInt32(s.strip), target: 2, targetIndex: UInt32(s.slot))) }
                }
                let kernelCopies = copyKernelEnabled && !copies.isEmpty
                // Without the copy kernel a row-phase reuse is two blits (its two row ranges).
                let phaseBlits = batch == 0 && !copyKernelEnabled ? phases : []
                // A missing encoder must fail the frame: committing half the work would corrupt every later frame.
                let chunkWork = batch == 0 && !descs.isEmpty
                if chunkWork {
                    for c in chunkedCopies {
                        c.data.withUnsafeBytes { memcpy(base + c.offset, $0.baseAddress!, $0.count) }
                    }
                    descs.withUnsafeBytes { memcpy(slot.chunkDescs.contents(), $0.baseAddress!, $0.count) }
                    horizontalDescs.withUnsafeBytes { memcpy(slot.horizontalDescs.contents(), $0.baseAddress!, $0.count) }
                    memset(slot.chunkStatus.contents(), 0xFF, descs.count * 4)
                }
                // Residual inputs of this batch's kernel commands (motion tiles, temporal strips) go to VRAM by DMA.
                let mirrored = mirror != nil ? batchCommandJobs + (planesOnGPU ? [] : batchV2Jobs) : []
                // Photo regions are read by their kernel straight from staging (each word once): copying them to the
                // VRAM mirror first took the full frame from 7.9 to 12.1 ms on the Radeon Pro 570. Only the tables of
                // codes of rank-word strips go to VRAM, because every pixel reads them three times.
                let rankedPhoto = batchPhoto.filter { photoCommands[$0].mode & 15 == 3 }
                if (!kernelCopies && !copies.isEmpty) || !batchUploads.isEmpty || chunkWork || !mirrored.isEmpty
                    || !rankedPhoto.isEmpty || !phaseBlits.isEmpty {
                    guard let blit = command.makeBlitCommandEncoder() else { throw VideoError.invalidFrame }
                    if let mirror {
                        for j in mirrored {
                            blit.copy(from: slot.payload, sourceOffset: jobs[j].offset, to: mirror,
                                      destinationOffset: jobs[j].offset, size: jobs[j].expected)
                        }
                    }
                    if let photoCodes {
                        let bytes = RetinaPhoto.lutWords * 4
                        for p in rankedPhoto {
                            blit.copy(from: slot.payload, sourceOffset: jobs[photoJob[p]].offset + RetinaPhoto.regionLUT * 4,
                                      to: photoCodes, destinationOffset: Int(photoCommands[p].strip) * bytes, size: bytes)
                        }
                    }
                    if chunkWork, let compressed {
                        blit.copy(from: slot.payload, sourceOffset: compressedStart, to: compressed,
                                  destinationOffset: compressedStart, size: cursor - compressedStart)
                    }
                    if !kernelCopies {
                        let buffers = [prior, dst, cache ?? dst]
                        for c in copies {
                            blit.copy(from: buffers[Int(c.source)], sourceOffset: Int(c.sourceIndex) * F.stripBytes,
                                      to: buffers[Int(c.target)], destinationOffset: Int(c.targetIndex) * F.stripBytes,
                                      size: F.stripBytes)
                        }
                    }
                    if let cache {
                        for p in phaseBlits {
                            let head = p.rA * F.pitch
                            blit.copy(from: cache, sourceOffset: (p.slotA + 1) * F.stripBytes - head, to: dst,
                                      destinationOffset: p.strip * F.stripBytes, size: head)
                            blit.copy(from: cache, sourceOffset: p.slotB * F.stripBytes, to: dst,
                                      destinationOffset: p.strip * F.stripBytes + head, size: F.stripBytes - head)
                        }
                    }
                    for u in batchUploads {
                        let targetOffset = u.strip * F.stripBytes
                        guard var mask = partialUploads[u.job] else {
                            blit.copy(from: slot.payload, sourceOffset: u.offset, to: dst,
                                      destinationOffset: targetOffset, size: F.stripBytes)
                            continue
                        }
                        blit.copy(from: prior, sourceOffset: targetOffset, to: dst, destinationOffset: targetOffset, size: F.stripBytes)
                        while mask != 0 {
                            let column = mask.trailingZeroBitCount
                            let run = (~(mask >> column)).trailingZeroBitCount
                            let width = run * 128 * 4
                            for row in 0..<F.rows {
                                let start = row * F.pitch + column * 128 * 4
                                blit.copy(from: slot.payload, sourceOffset: u.offset + start, to: dst,
                                          destinationOffset: targetOffset + start, size: width)
                            }
                            mask &= ~(((UInt64(1) << run) - 1) << column)
                        }
                    }
                    blit.endEncoding()
                }
                // Consolidate all compute stages for this batch (VRAM strip copy, chunked LZ4/horizontal/temporal,
                // motion/temporal reconstruct, photo, chroma422, chroma420) into ONE compute command encoder to avoid
                // redundant encoder-switch flushes on discrete GPUs.
                let hasChunkCompute = chunkWork && compressed != nil && lz4Pipeline != nil && horizontalPipeline != nil
                let hasPhotoCompute = !batchPhoto.isEmpty && photoPipeline != nil && photoCodes != nil && chromaWork != nil
                let hasChroma422 = !batchChroma422.isEmpty && chromaPipeline != nil && chromaWork != nil
                let hasChroma420 = !batchChroma420.isEmpty && chromaPipeline != nil && chromaWork != nil
                if kernelCopies || hasChunkCompute || !batchCommands.isEmpty || !batchV2.isEmpty || hasPhotoCompute
                    || hasChroma422 || hasChroma420 {
                    guard let enc = command.makeComputeCommandEncoder() else { throw VideoError.invalidFrame }
                    if kernelCopies {
                        copies.withUnsafeBytes { memcpy(slot.copies.contents(), $0.baseAddress!, $0.count) }
                        enc.setComputePipelineState(copyPipeline)
                        enc.setBuffer(prior, offset: 0, index: 0)
                        enc.setBuffer(dst, offset: 0, index: 1)
                        enc.setBuffer(cache ?? dst, offset: 0, index: 2)
                        enc.setBuffer(slot.copies, offset: 0, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: F.stripBytes / 16 / 256, height: copies.count, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                    if hasChunkCompute, let compressed, let lz4Pipeline, let horizontalPipeline {
                        enc.setComputePipelineState(lz4Pipeline)
                        enc.setBuffer(compressed, offset: 0, index: 0)
                        enc.setBuffer(slot.chunkDescs, offset: 0, index: 1)
                        enc.setBuffer(dst, offset: 0, index: 2)
                        enc.setBuffer(slot.chunkStatus, offset: 0, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: descs.count, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: lz4Pipeline.threadExecutionWidth,
                                                                                height: 1, depth: 1))
                        if !horizontalDescs.isEmpty {
                            enc.setComputePipelineState(horizontalPipeline)
                            enc.setBuffer(dst, offset: 0, index: 0)
                            enc.setBuffer(slot.horizontalDescs, offset: 0, index: 1)
                            enc.dispatchThreadgroups(MTLSize(width: horizontalDescs.count, height: 1, depth: 1),
                                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        }
                        if !temporalCommands.isEmpty {
                            let stride = MemoryLayout<Command>.stride
                            temporalCommands.withUnsafeBytes {
                                memcpy(slot.commands.contents() + commandOffset, $0.baseAddress!, $0.count)
                            }
                            enc.setComputePipelineState(pipeline)
                            enc.setBuffer(prior, offset: 0, index: 0)
                            enc.setBuffer(dst, offset: 0, index: 1)
                            enc.setBuffer(dst, offset: 0, index: 2)
                            enc.setBuffer(slot.commands, offset: commandOffset, index: 3)
                            enc.dispatchThreadgroups(MTLSize(width: F.width / 4 / 64, height: F.rows / 4, depth: temporalCommands.count),
                                                     threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
                            commandOffset += (temporalCommands.count * stride + 255) / 256 * 256
                        }
                    }
                    if !batchCommands.isEmpty {
                        let stride = MemoryLayout<Command>.stride
                        batchCommands.withUnsafeBytes {
                            memcpy(slot.commands.contents() + commandOffset, $0.baseAddress!, $0.count)
                        }
                        enc.setComputePipelineState(pipeline)
                        enc.setBuffer(prior, offset: 0, index: 0)
                        enc.setBuffer(dst, offset: 0, index: 1)
                        enc.setBuffer(mirror ?? slot.payload, offset: 0, index: 2)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: F.width / 4 / 64, height: F.rows / 4, depth: batchCommands.count),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
                        commandOffset += (batchCommands.count * stride + 255) / 256 * 256
                    }
                    if !batchV2.isEmpty {
                        // Tag 10: the plane kernel of the chroma path turns each record's residual blocks into
                        // differences in VRAM (the CPU ran only the plane coder), in the layout the reconstruct
                        // kernel reads; then one reconstruct pass over these strips, as for Tag 4.
                        var residuals = mirror ?? slot.payload
                        if planesOnGPU, let chromaPipeline, let chromaWork {
                            residuals = chromaWork
                            if !batchV2Jobs.isEmpty {
                                let stride = MemoryLayout<ChromaCommand>.stride
                                let cmds = batchV2Jobs.map {
                                    ChromaCommand(strip: UInt32(jobs[$0].strip), base: UInt32(jobs[$0].offset / 4), mode: 0,
                                                  blockCount: UInt32(jobs[$0].blocks), maskLo: 0, maskHi: 0, tileCount: 0, tableOff: 0)
                                }
                                let maxBlocks = Int(cmds.reduce(UInt32(0)) { max($0, $1.blockCount) })
                                _ = cmds.withUnsafeBytes {
                                    memcpy(slot.commands.contents() + commandOffset, $0.baseAddress!, $0.count)
                                }
                                enc.setComputePipelineState(chromaPipeline.unpack)
                                enc.setBuffer(slot.payload, offset: 0, index: 0)
                                enc.setBuffer(chromaWork, offset: 0, index: 1)
                                enc.setBuffer(slot.commands, offset: commandOffset, index: 2)
                                enc.dispatchThreadgroups(MTLSize(width: maxBlocks, height: cmds.count, depth: 1),
                                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                                commandOffset += (cmds.count * stride + 255) / 256 * 256
                            }
                        }
                        let stride = MemoryLayout<Command>.stride
                        batchV2.withUnsafeBytes {
                            memcpy(slot.commands.contents() + commandOffset, $0.baseAddress!, $0.count)
                        }
                        enc.setComputePipelineState(pipeline)
                        enc.setBuffer(prior, offset: 0, index: 0)
                        enc.setBuffer(dst, offset: 0, index: 1)
                        enc.setBuffer(residuals, offset: 0, index: 2)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: F.width / 4 / 64, height: F.rows / 4, depth: batchV2.count),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
                        commandOffset += (batchV2.count * stride + 255) / 256 * 256
                    }
                    if hasPhotoCompute, let photoPipeline, let photoCodes, let photoWork = chromaWork {
                        let stride = MemoryLayout<PhotoCommand>.stride
                        batchPhoto.map { photoCommands[$0] }.withUnsafeBytes {
                            memcpy(slot.commands.contents() + commandOffset, $0.baseAddress!, $0.count)
                        }
                        enc.setComputePipelineState(photoPipeline.unpack0)
                        enc.setBuffer(slot.payload, offset: 0, index: 0)
                        enc.setBuffer(photoWork, offset: 0, index: 1)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 2)
                        enc.dispatchThreadgroups(MTLSize(width: RetinaPhoto.blocksPerPiece, height: batchPhoto.count, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        enc.setComputePipelineState(photoPipeline.row0)
                        enc.setBuffer(photoWork, offset: 0, index: 0)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 1)
                        enc.dispatchThreadgroups(MTLSize(width: 1, height: batchPhoto.count, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        if onePassPhoto {
                            enc.setComputePipelineState(photoPipeline.strip)
                            enc.setBuffer(slot.payload, offset: 0, index: 0)
                            enc.setBuffer(dst, offset: 0, index: 1)
                            enc.setBuffer(slot.commands, offset: commandOffset, index: 2)
                            enc.setBuffer(photoCodes, offset: 0, index: 3)
                            enc.setBuffer(photoWork, offset: 0, index: 4)
                            enc.dispatchThreadgroups(MTLSize(width: F.width / 32 / 32, height: batchPhoto.count, depth: 1),
                                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        } else {
                            enc.setComputePipelineState(photoPipeline.rows)
                            enc.setBuffer(slot.payload, offset: 0, index: 0)
                            enc.setBuffer(dst, offset: 0, index: 1)
                            enc.setBuffer(slot.commands, offset: commandOffset, index: 2)
                            // Rows 2 to 63 of every strip, 32 columns a thread.
                            enc.dispatchThreadgroups(MTLSize(width: F.width / 32 / 32, height: (F.rows - 2) / 2, depth: batchPhoto.count),
                                                     threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
                            enc.setComputePipelineState(photoPipeline.columns)
                            enc.setBuffer(photoWork, offset: 0, index: 0)
                            enc.setBuffer(dst, offset: 0, index: 1)
                            enc.setBuffer(slot.commands, offset: commandOffset, index: 2)
                            enc.setBuffer(photoCodes, offset: 0, index: 3)
                            enc.dispatchThreadgroups(MTLSize(width: F.width / 4 / 64, height: batchPhoto.count, depth: 1),
                                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        }
                        commandOffset += (batchPhoto.count * stride + 255) / 256 * 256
                    }
                    if hasChroma422, let chromaPipeline, let chromaWork {
                        let stride = MemoryLayout<ChromaCommand>.stride
                        let cmds = batchChroma422.map { chroma422Commands[$0] }
                        let maxBlocks = Int(cmds.reduce(UInt32(0)) { max($0, $1.blockCount) })
                        let hasFull = cmds.contains { ($0.mode & UInt32(RetinaChroma.tileMaskedBit)) == 0 }
                        _ = cmds.withUnsafeBytes {
                            memcpy(slot.commands.contents() + commandOffset, $0.baseAddress!, $0.count)
                        }
                        enc.setComputePipelineState(chromaPipeline.unpack)
                        enc.setBuffer(slot.payload, offset: 0, index: 0)
                        enc.setBuffer(chromaWork, offset: 0, index: 1)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 2)
                        enc.dispatchThreadgroups(MTLSize(width: maxBlocks, height: cmds.count, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        if hasFull {
                            enc.setComputePipelineState(chromaPipeline.row0)
                            enc.setBuffer(chromaWork, offset: 0, index: 0)
                            enc.setBuffer(slot.commands, offset: commandOffset, index: 1)
                            enc.dispatchThreadgroups(MTLSize(width: 1, height: cmds.count, depth: 1),
                                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        }
                        enc.setComputePipelineState(chromaPipeline.c422)
                        enc.setBuffer(chromaWork, offset: 0, index: 0)
                        enc.setBuffer(prior, offset: 0, index: 1)
                        enc.setBuffer(dst, offset: 0, index: 2)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: 40, height: cmds.count, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        commandOffset += (cmds.count * stride + 255) / 256 * 256
                    }
                    if hasChroma420, let chromaPipeline, let chromaWork {
                        let stride = MemoryLayout<ChromaCommand>.stride
                        let cmds = batchChroma420.map { chroma420Commands[$0] }
                        let maxBlocks = Int(cmds.reduce(UInt32(0)) { max($0, $1.blockCount) })
                        let hasFull = cmds.contains { ($0.mode & UInt32(RetinaChroma.tileMaskedBit)) == 0 }
                        _ = cmds.withUnsafeBytes {
                            memcpy(slot.commands.contents() + commandOffset, $0.baseAddress!, $0.count)
                        }
                        enc.setComputePipelineState(chromaPipeline.unpack)
                        enc.setBuffer(slot.payload, offset: 0, index: 0)
                        enc.setBuffer(chromaWork, offset: 0, index: 1)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 2)
                        enc.dispatchThreadgroups(MTLSize(width: maxBlocks, height: cmds.count, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        if hasFull {
                            enc.setComputePipelineState(chromaPipeline.row0)
                            enc.setBuffer(chromaWork, offset: 0, index: 0)
                            enc.setBuffer(slot.commands, offset: commandOffset, index: 1)
                            enc.dispatchThreadgroups(MTLSize(width: 2, height: cmds.count, depth: 1),
                                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        }
                        enc.setComputePipelineState(chromaPipeline.c420)
                        enc.setBuffer(chromaWork, offset: 0, index: 0)
                        enc.setBuffer(prior, offset: 0, index: 1)
                        enc.setBuffer(dst, offset: 0, index: 2)
                        enc.setBuffer(slot.commands, offset: commandOffset, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: 20, height: cmds.count, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                        commandOffset += (cmds.count * stride + 255) / 256 * 256
                    }
                    enc.endEncoding()
                }
                let final = batch == batches - 1
                if final, let probe = probes?[target] {
                    guard let blit = command.makeBlitCommandEncoder() else { throw VideoError.invalidFrame }
                    let row = RetinaProbe.y0 + RetinaProbe.block / 2
                    blit.copy(from: dst, sourceOffset: row * F.pitch + RetinaProbe.x0 * 4, to: probe, destinationOffset: 0,
                              size: probe.length)
                    blit.endEncoding()
                }
                let checkChunks = chunkWork ? descs.count : 0
                let statusBuffer = slot.chunkStatus
                command.addCompletedHandler { done in
                    // A GPU error or reset leaves the reference chain wrong: refuse later frames so the viewer
                    // reconnects and starts again from a full frame. Same for any chunk the LZ4 kernel rejected.
                    if done.status != .completed { gate.fault() }
                    if checkChunks > 0 {
                        let status = statusBuffer.contents().bindMemory(to: UInt32.self, capacity: checkChunks)
                        if (0..<checkChunks).contains(where: { status[$0] != 0 }) { gate.fault() }
                    }
                    if final { gate.returnSlot() }
                }
                command.commit()
                lastBatches.append((command, Double(DispatchTime.now().uptimeNanoseconds) / 1e9, inflated))
                last = command
                if final { finished = true }
            }
            guard let command = last else { throw VideoError.invalidFrame }
            for s in stashes { cacheValid[s.slot] = true }
            stagingIndex = (stagingIndex + 1) % staging.count
            staleMasks[target] = 0
            for i in 0..<frames.count where i != target { staleMasks[i] |= frame.mask }
            lastTarget = target
            current = (current + 1) % frames.count
            let number = next
            next &+= 1
            lastDecodeMilliseconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            return RetinaGPUFrame(buffer: dst, mask: frame.mask, number: number, command: command,
                                  probe: probes?[target], depth8: depth8) {
                gate.unpin(target)
            }
        }
    }
#endif
