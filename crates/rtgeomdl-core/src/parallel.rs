pub const MIN_PARALLEL_WORK: usize = 240_000;

pub const WORK_PER_CHUNK: usize = MIN_PARALLEL_WORK / 2;

const MAX_CHUNKS_PER_THREAD: usize = 4;

#[inline]
pub fn plan_chunks_with_threads(len: usize, work_per_item: usize, threads: usize) -> Option<usize> {
    if len < 2 || work_per_item == 0 || threads <= 1 {
        return None;
    }

    let total_work = len.saturating_mul(work_per_item);
    if total_work < MIN_PARALLEL_WORK {
        return None;
    }

    let max_chunks = threads.saturating_mul(MAX_CHUNKS_PER_THREAD).max(2);
    let target_chunks = (total_work / WORK_PER_CHUNK).clamp(2, max_chunks);
    let chunk_size = len.div_ceil(target_chunks).max(1);

    if chunk_size >= len {
        None
    } else {
        Some(chunk_size)
    }
}

#[inline]
pub fn plan_parallel_chunk(len: usize, work_per_item: usize) -> Option<usize> {
    if len < 2 || work_per_item == 0 {
        return None;
    }
    let total_work = len.saturating_mul(work_per_item);
    if total_work < MIN_PARALLEL_WORK {
        return None;
    }
    let threads = rayon::current_num_threads();
    plan_chunks_with_threads(len, work_per_item, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_chunks_threshold_and_single_thread_guards() {
        assert_eq!(plan_chunks_with_threads(0, 100, 8), None);
        assert_eq!(plan_chunks_with_threads(1, 1_000_000, 8), None);
        assert_eq!(plan_chunks_with_threads(10_000, 0, 8), None);
        assert_eq!(plan_chunks_with_threads(10_000, 100, 0), None);
        assert_eq!(plan_chunks_with_threads(10_000, 100, 1), None);

        let below = MIN_PARALLEL_WORK / 40 - 1;
        let at_thresh = MIN_PARALLEL_WORK / 40;
        assert_eq!(plan_chunks_with_threads(below, 40, 8), None);

        assert_eq!(
            plan_chunks_with_threads(at_thresh, 40, 8),
            Some(at_thresh / 2)
        );
    }

    #[test]
    fn test_plan_chunks_gradual_fanout_and_saturation() {
        let threads = 8;
        let at_thresh = MIN_PARALLEL_WORK / 40;

        assert_eq!(
            plan_chunks_with_threads(at_thresh * 2, 40, threads),
            Some(at_thresh / 2)
        );

        let c6 = plan_chunks_with_threads(at_thresh * 3, 40, threads).unwrap();
        assert_eq!((at_thresh * 3).div_ceil(c6), 6);

        let n = MIN_PARALLEL_WORK * 8;
        let chunk = plan_chunks_with_threads(n, 44, threads).unwrap();
        assert_eq!(chunk, n.div_ceil(threads * MAX_CHUNKS_PER_THREAD));
        assert_eq!(n.div_ceil(chunk), 32);
    }

    #[test]
    fn test_plan_chunks_heavy_items_and_overflow_safety() {
        let heavy = MIN_PARALLEL_WORK / 2 + 1;
        assert_eq!(plan_chunks_with_threads(2, heavy, 4), Some(1));
        assert_eq!(plan_chunks_with_threads(10, heavy, 4), Some(1));

        let chunk = plan_chunks_with_threads(usize::MAX, usize::MAX, 8);
        assert!(chunk.is_some());
    }
}
