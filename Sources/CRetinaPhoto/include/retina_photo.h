#ifndef RETINA_PHOTO_H
#define RETINA_PHOTO_H
#include <stddef.h>
#include <stdint.h>

// Photo strip codec. Residual: every pixel minus the pixel above it, per colour field (no borrow between fields),
// zigzag so small differences of either sign have only low bits set, then bit-transposed in blocks of
// RETINA_PHOTO_BLOCK pixels (bitshuffle, 32-bit elements), which gives 32 bit planes of 256 bytes per block. Row 0
// of a strip predicts from the pixel to its left (strips stay independent).
// Plane coder, per block: [present u32][raw u32], then for every present plane either its 256 bytes (raw), or
// [group mask u32] and, per nonzero 8-byte group, [byte mask u8][its nonzero bytes]. High planes are absent, the
// lowest ones raw, the ones between sparse; nothing is searched or matched, so both directions run near memcpy speed.
// `layout`: 0 = 10-bit fields at bits 0, 10, 20 plus 2 alpha bits (ARGB2101010LEPacked), 1 = four 8-bit fields (BGRA),
// 2 = the 10-bit fields with each difference split into a multiple of 4 and a remainder (pictures from 8-bit sources).
// Layouts 1 and 2 (and the rank words below, coded as layout 1) take two more bits in `layout`: 16 = the blue
// difference is stored minus the green difference, 32 = the same for red (in layout 2 this applies to q, the multiple
// of 4). Pictures decoded from video carry most of their detail in luma, so the three differences are nearly equal
// and two of them shrink to almost nothing; grey text and interface art lose two fields of three.
// Rank words (the record's layout 3) are for 10-bit strips that use at most 256 codes per field, which is every
// picture drawn through an 8-bit path (the codes are then about 4 apart, unevenly): each field's code is replaced by
// its index among the codes the strip uses, and the words are coded as layout 1. `retina_photo_rank` makes them and
// the table of codes; the `_ranked` decoders turn them back into 10-bit pixels.
// Pixel pointers may be unaligned. A strip is handled in pieces (pixels [first, first + count) in row order, `count`
// a multiple of RETINA_PHOTO_BLOCK) so a piece stays in cache from the wire bytes to the finished pixels.
enum { RETINA_PHOTO_BLOCK = 2048, RETINA_PHOTO_GROUP_PIXELS = 128 };

/// Pixels [first, first + count) of `strip` (rows of `width`) -> coded residual at `out`. Returns the bytes written,
/// 0 when they would not fit in `capacity` (the caller stores the piece with `retina_photo_forward`), or a negative
/// error.
long retina_photo_encode(const void *strip, void *out, size_t capacity, size_t width, size_t first, size_t count, int layout);
/// `size` coded bytes -> pixels [first, first + count) of `strip`; everything before `first` must already be decoded.
/// `above`: NULL, or `width` words the caller keeps across the pieces of one strip, decoded in order from `first` 0;
/// the strip is then only written (with cache-bypassing stores where the CPU has them), never read back. Use it
/// for strips nobody reads soon, such as GPU staging memory.
/// Returns 0, or a negative error (malformed or short input).
int retina_photo_decode(const void *in, size_t size, void *strip, size_t width, size_t first, size_t count, int layout,
                        uint32_t *above);
/// The uncoded form of a piece: its transposed residual, `count` * 4 bytes. Returns 0, or a negative error.
int retina_photo_forward(const void *strip, void *out, size_t width, size_t first, size_t count, int layout);
int retina_photo_inverse(const void *in, void *strip, size_t width, size_t first, size_t count, int layout, uint32_t *above);
/// Coded size of `count` pixels (a multiple of 64, at most RETINA_PHOTO_BLOCK) of one row, given the row above: a
/// sample the encoder uses to decide whether this codec pays for a strip. Negative on error.
long retina_photo_sample(const void *row, const void *above, size_t count, int layout);


enum { RETINA_PHOTO_TABLE = 384, RETINA_PHOTO_LUT = 768 };
/// `count` 10-bit pixels of `strip` -> rank words at `ranks` (byte k = index of field k's code among the codes that
/// field uses in the strip, in code order; byte 3 = the alpha bits) and `table` (RETINA_PHOTO_TABLE bytes: for
/// fields 0, 1, 2 a 1024-bit map of the codes used). Returns 0, or -1 when a field uses more than 256 codes
/// (`ranks` is then not usable).
int retina_photo_rank(const void *strip, size_t count, uint8_t *table, void *ranks);
/// `table` -> `lut` (RETINA_PHOTO_LUT words: 256 per field, each code already shifted to its field). Returns 0, or -1
/// when a field lists more than 256 codes.
int retina_photo_palette(const uint8_t *table, uint32_t *lut);
/// As `retina_photo_decode` / `retina_photo_inverse` for pieces coded from rank words: `layout` carries only the
/// green bits (16, 32); `above` is required (`width` words, kept by the caller across the pieces of one strip,
/// decoded in order from `first` 0); `stream` nonzero when the strip is write-only memory (see above).
int retina_photo_decode_ranked(const void *in, size_t size, void *strip, size_t width, size_t first, size_t count,
                               int layout, uint32_t *above, const uint32_t *lut, int stream);
int retina_photo_inverse_ranked(const void *in, void *strip, size_t width, size_t first, size_t count, int layout,
                                uint32_t *above, const uint32_t *lut, int stream);
/// For a decoder that finishes the strip elsewhere (a GPU kernel): one piece (`size` bytes, `count` pixels; `coded`
/// zero when it is the uncoded transposed residual) -> its bit planes at `planes`, only the ones that are not absent,
/// one after the other (64 words each, block by block in plane order; room for `count` words), written past the
/// cache. `table` receives two words per block: the word index of the block's first plane (`base` + the words
/// written before it) and the mask of its planes present. Word g of plane p holds bit p of the residual words of
/// pixels 32g ... 32g + 31 of the block, pixel 32g + j at bit j. Returns the words written, or a negative error.
long retina_photo_planes(const void *in, size_t size, size_t count, int coded, void *planes, uint32_t base, uint32_t *table);

/// GPU photo staging. Each table entry is [word offset from region start, present-plane mask].
/// `blocks` takes two words per 2048-pixel block; `groups` takes two per 128 pixels. Starting at
/// `planes`, each group contributes four words for every set bit in its mask. `planes` needs room
/// for `count` words. Returns the words actually written, or a negative error for malformed input.
long retina_photo_grouped_planes(const void *input, size_t size, size_t count, int coded,
                                uint32_t *planes, uint32_t base, uint32_t *blocks, uint32_t *groups);


/// Sample by field, for choosing the green bits: coded sizes of `count` pixels (a multiple of 64, at most
/// RETINA_PHOTO_BLOCK) of one row given the row above, for `layout` 1 (also rank words) or 2: sizes[0...2] = fields
/// 0, 1, 2 as they are, sizes[3] = field 0 with green folded in, sizes[4] = field 2 with green folded in, sizes[5] =
/// everything else (block header, alpha). Returns 0, or a negative error.
int retina_photo_sample_fields(const void *row, const void *above, size_t count, int layout, long sizes[6]);

/// Which tiles of a strip are the same in two pictures. Tile c is the `tile` bytes at offset c * `tile` of each of
/// the strip's `rows` rows; rows of `a` are `pitch` bytes apart, row y of the other picture starts at
/// `b_rows[y] + b_offset`. Bit c of the result is set when bit c of `candidates` is and every row of tile c is equal
/// byte for byte. Only candidate tiles are read, and a tile is not read past its first row that differs.
/// The rows are walked in address order, all candidates of a row before the next row: comparing tile by tile instead
/// strides through both pictures in 512-byte pieces that no prefetcher follows, and a 5K frame then takes 6 ms
/// where this takes 1 (M4 Pro, one core).
uint64_t retina_tiles_equal(const void *a, size_t pitch, const void *const *b_rows, ptrdiff_t b_offset, size_t rows,
                            size_t tile, uint64_t candidates);

/// Encode `blocks` blocks of `RETINA_PHOTO_BLOCK` zigzagged 32-bit motion residual words using bitshuffle + `code_planes`.
/// Returns bytes written, `0` when they would not fit in `capacity`, or a negative error.
long retina_motion_planes_encode(const uint32_t *zig_words, void *out, size_t capacity, size_t blocks);

/// Decode `blocks` blocks encoded by `retina_motion_planes_encode` into `blocks * RETINA_PHOTO_BLOCK` zigzagged 32-bit
/// residual words. Returns `0` on success, or a negative error.
long retina_motion_planes_decode(const void *in, size_t size, uint32_t *zig_words, size_t blocks);

// Work interval (retina_interval.c). A frame's encode is a few milliseconds of work sixty times a second, and
// macOS sizes a core's speed by how busy its threads have been: threads that sleep most of the time are run slowly,
// whatever their QoS. Measured on an M4 Pro, comparing one 5K frame with the last (118 MB read) takes 1.2 ms back to
// back and 7 ms when it is done once every 16.7 ms, at user-interactive QoS and on a time-constraint thread alike.
// Declared as a work interval with a deadline (the mechanism audio render threads use), the same compare every
// 16.7 ms takes 1.3 ms: a fifth of the processor time, and the frame leaves that much sooner.
typedef struct { uint64_t opaque[8]; } retina_interval_token;
/// An interval for one stream of bursts, or NULL where the system has none (before macOS 11).
void *retina_interval_create(const char *name);
void retina_interval_destroy(void *interval);
/// The calling thread joins and declares a burst that should be finished `deadline_ns` from now. One burst at a
/// time per interval. Returns 0 when it started (then `retina_interval_end` must follow on this thread).
int retina_interval_begin(void *interval, uint64_t deadline_ns, retina_interval_token *token);
void retina_interval_end(void *interval, retina_interval_token *token);
/// Another thread working on the burst joins for as long as it does. Returns 0 when it joined (then
/// `retina_interval_leave` must follow on this thread, before it goes back to its pool); nonzero also for the
/// thread that began the burst, which is a member already.
int retina_interval_join(void *interval, retina_interval_token *token);
void retina_interval_leave(void *interval, retina_interval_token *token);

#endif
