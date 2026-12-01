//! Size classes.
//!
//! Classes 0..8 are 16, 32, ..., 128 bytes. Above that, every power-of-two range
//! `[2^k, 2^(k+1))` is split into 8 classes, so a block wastes at most 12.5% of
//! its size. The largest small class is [`MAX_SMALL`]. Every class size is a
//! multiple of 16.

use core::alloc::Layout;

use crate::segment::SLOT_SIZE;

/// Largest block served from small size-class pages.
pub(crate) const MAX_SMALL: usize = 128 * 1024;

/// Largest single-block medium span served directly from 1 MiB segments
/// (`align <= SLOT_SIZE`, up to 32 × 16 KiB slots); anything larger takes
/// the shared 64 MiB arena or OS large-mapping path.
pub(crate) const MAX_MEDIUM: usize = 512 << 10;

/// Number of size classes.
pub(crate) const NUM_CLASSES: usize = 88;

/// Pseudo-class stored in `Page::class` and `Segment::classes` for medium
/// single-block spans (`MAX_SMALL < size <= MAX_MEDIUM`, `align <= SLOT_SIZE`).
pub(crate) const MEDIUM_CLASS: u8 = NUM_CLASSES as u8;

const _: () = assert!((MEDIUM_CLASS as usize) < (crate::reap::REAP_CLASS as usize));

/// Largest size served via the O(1) direct lookup table (`direct[0..DIRECT_SLOTS]`).
pub(crate) const DIRECT_MAX: usize = 1024;
/// Entries in the direct lookup table: `(size + 15) >> 4` for `0..=DIRECT_MAX`.
pub(crate) const DIRECT_SLOTS: usize = DIRECT_MAX / 16 + 1;
/// Highest size class covered by the direct lookup table (`size_of(31) == 1024`).
pub(crate) const DIRECT_MAX_CLASS: usize = 31;
/// Highest size class whose base span is a single 16 KiB slot (`size_of(47) == 4096`).
pub(crate) const MAX_BASE_SINGLE_SLOT_CLASS: usize = 47;

/// Minimum number of blocks a multi-slot page should hold.
const MIN_BLOCKS_PER_PAGE: usize = 4;

const fn compute_size(c: usize) -> usize {
    if c < 8 {
        16 * (c + 1)
    } else {
        let k = 7 + (c - 8) / 8;
        let j = (c - 8) % 8;
        (1 << k) + (j + 1) * (1 << (k - 3))
    }
}

const SIZES: [usize; NUM_CLASSES] = {
    let mut t = [0; NUM_CLASSES];
    let mut c = 0;
    while c < NUM_CLASSES {
        t[c] = compute_size(c);
        c += 1;
    }
    t
};

const _: () = assert!(SIZES[NUM_CLASSES - 1] == MAX_SMALL);
const _: () = assert!(SIZES[DIRECT_MAX_CLASS] == DIRECT_MAX);
const _: () = assert!(SIZES[MAX_BASE_SINGLE_SLOT_CLASS] * MIN_BLOCKS_PER_PAGE <= SLOT_SIZE);
const _: () = assert!(SIZES[MAX_BASE_SINGLE_SLOT_CLASS + 1] * MIN_BLOCKS_PER_PAGE > SLOT_SIZE);

/// Inclusive range `(lo, hi)` of indices in `direct[0..DIRECT_SLOTS]` that map
/// to class `c` (`c <= DIRECT_MAX_CLASS`). Index `0` aliases class `0` so
/// `(size + 15) >> 4` works for `size == 0` too.
#[inline(always)]
pub(crate) const fn direct_range(c: usize) -> (usize, usize) {
    if c == 0 {
        (0, 1)
    } else {
        (SIZES[c - 1] / 16 + 1, SIZES[c] / 16)
    }
}

/// Block size of class `c`.
#[inline(always)]
pub(crate) fn size_of(c: usize) -> usize {
    debug_assert!(c < NUM_CLASSES);
    // SAFETY: every caller passes a class from `class_of`/`class_for`, which are < NUM_CLASSES.
    unsafe { *SIZES.get_unchecked(c) }
}

/// Smallest class whose block size is `>= size`. Requires `1 <= size <= MAX_SMALL`.
#[inline(always)]
pub(crate) fn class_of(size: usize) -> usize {
    debug_assert!((1..=MAX_SMALL).contains(&size));
    if size <= 128 {
        (size - 1) >> 4
    } else {
        let s = size - 1;
        let k = (usize::BITS - 1 - s.leading_zeros()) as usize;
        let j = (s >> (k - 3)) & 7;
        8 + (k - 7) * 8 + j
    }
}

/// The class serving `layout`, or `None` for the large path.
#[inline(always)]
pub(crate) fn class_for(layout: Layout) -> Option<usize> {
    let (size, align) = (layout.size(), layout.align());
    if size > MAX_SMALL || align > SLOT_SIZE {
        return None;
    }
    let size = size.max(1);
    if align <= 16 {
        // Every class size is a multiple of 16 and pages are slot-aligned.
        return Some(class_of(size));
    }
    aligned_class(size, align)
}

/// Smallest class `>= size` whose block size is a multiple of `align`. Blocks
/// start at `page_start + i * block_size` with slot-aligned pages, so that
/// makes every block `align`-aligned.
#[cold]
fn aligned_class(size: usize, align: usize) -> Option<usize> {
    let size = size.checked_next_multiple_of(align)?;
    if size > MAX_SMALL {
        return None;
    }
    (class_of(size)..NUM_CLASSES).find(|&c| SIZES[c].is_multiple_of(align))
}

/// Whether `layout` (nonzero size) is served as a medium single-block span in a
/// 1 MiB segment rather than a shared-arena or OS large mapping.
#[inline(always)]
pub(crate) fn is_medium(layout: Layout) -> bool {
    let size = layout.size();
    size > MAX_SMALL && size <= MAX_MEDIUM && layout.align() <= SLOT_SIZE
}

/// Number of 16 KiB slots needed for a medium span of `size` bytes (`9..=32`).
#[inline(always)]
pub(crate) fn medium_slots(size: usize) -> usize {
    debug_assert!(size > MAX_SMALL && size <= MAX_MEDIUM);
    size.div_ceil(SLOT_SIZE)
}

/// Number of 16 KiB slots a page of class `c` spans by default (base span).
pub(crate) fn span_slots(c: usize) -> usize {
    (size_of(c) * MIN_BLOCKS_PER_PAGE)
        .div_ceil(SLOT_SIZE)
        .max(1)
}

/// Adaptive slot count for a new page of class `c` when `active_pages` pages
/// of that class are already live: starts lean at `span_slots(c)` (`16 KiB` for
/// classes `<= 4 KiB`) so cold/multi-thread heaps stay tiny, then scales
/// `2 -> 4` slots (`32 -> 64 KiB`) for hot classes.
#[inline(always)]
pub(crate) fn adaptive_span_slots(c: usize, active_pages: u16) -> usize {
    let base = span_slots(c);
    match active_pages {
        0 => base,
        1 => base.max(2),
        _ => base.max(4),
    }
}

/// Number of blocks in a page of class `c` spanning `slots` slots.
#[inline(always)]
pub(crate) fn capacity_for_span(c: usize, slots: usize) -> usize {
    slots * SLOT_SIZE / size_of(c)
}

/// Number of blocks in a base-span page of class `c`.
#[cfg(test)]
pub(crate) fn capacity(c: usize) -> usize {
    capacity_for_span(c, span_slots(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_increasing_multiples_of_16() {
        for c in 0..NUM_CLASSES {
            assert_eq!(SIZES[c] % 16, 0);
            if c > 0 {
                assert!(SIZES[c] > SIZES[c - 1]);
                if SIZES[c - 1] >= 128 {
                    // at most 12.5% apart
                    assert!(SIZES[c] - SIZES[c - 1] <= SIZES[c - 1] / 8);
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // 128K iterations; covered natively
    fn class_of_is_the_smallest_fitting_class() {
        for size in 1..=MAX_SMALL {
            let c = class_of(size);
            assert!(SIZES[c] >= size, "size {size} -> class {c}");
            assert!(c == 0 || SIZES[c - 1] < size, "size {size} -> class {c}");
        }
    }

    #[test]
    fn aligned_classes_are_aligned_and_minimal() {
        for align in [32, 64, 128, 4096, SLOT_SIZE] {
            for size in [1, 17, 100, 1000, 5000, 70_000, MAX_SMALL] {
                let l = Layout::from_size_align(size, align).unwrap();
                match class_for(l) {
                    Some(c) => {
                        assert_eq!(SIZES[c] % align, 0);
                        assert!(SIZES[c] >= size);
                    }
                    None => assert!(size.next_multiple_of(align) > MAX_SMALL),
                }
            }
        }
        let l = Layout::from_size_align(8, 2 * SLOT_SIZE).unwrap();
        assert!(class_for(l).is_none());
    }

    #[test]
    fn direct_ranges_partition_direct_slots() {
        let mut table = [usize::MAX; DIRECT_SLOTS];
        for c in 0..=DIRECT_MAX_CLASS {
            let (lo, hi) = direct_range(c);
            assert!(lo <= hi && hi < DIRECT_SLOTS);
            for slot in &mut table[lo..=hi] {
                assert_eq!(*slot, usize::MAX, "overlapping direct range");
                *slot = c;
            }
        }
        assert_eq!(table[0], 0);
        for size in 1..=DIRECT_MAX {
            let idx = (size + 15) >> 4;
            assert_eq!(table[idx], class_of(size), "size {size}");
        }
    }

    #[test]
    fn pages_hold_enough_blocks() {
        for c in 0..NUM_CLASSES {
            assert!(span_slots(c) <= 32);
            assert!(capacity(c) >= 1);
            if span_slots(c) > 1 {
                assert!(capacity(c) >= MIN_BLOCKS_PER_PAGE);
            }
        }
    }
}
