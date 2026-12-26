#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(any(feature = "parallel", test))]
pub const MIN_PARALLEL_WORK: usize = 240_000;

#[cfg(any(feature = "parallel", test))]
pub const WORK_PER_CHUNK: usize = MIN_PARALLEL_WORK / 2;

#[cfg(any(feature = "parallel", test))]
const MAX_CHUNKS_PER_THREAD: usize = 4;

// A whole curve tile is already a substantial independent job. Let a
// worker take as little as a quarter chunk when there is a full chunk of
// aggregate work, without starting Rayon for tiny element-wise kernels.
#[cfg(any(feature = "parallel", test))]
#[inline]
fn min_work(work_per_item: usize) -> usize {
    if work_per_item >= WORK_PER_CHUNK / MAX_CHUNKS_PER_THREAD {
        WORK_PER_CHUNK
    } else {
        MIN_PARALLEL_WORK
    }
}

#[cfg(any(feature = "parallel", test))]
#[inline]
pub fn plan_chunks_with_threads(len: usize, work_per_item: usize, threads: usize) -> Option<usize> {
    if len < 2 || work_per_item == 0 || threads <= 1 {
        return None;
    }

    let total_work = len.saturating_mul(work_per_item);
    if total_work < min_work(work_per_item) {
        return None;
    }

    let max_chunks = threads.saturating_mul(MAX_CHUNKS_PER_THREAD).max(2);
    let mut target_chunks = (total_work / WORK_PER_CHUNK).clamp(2, max_chunks);
    if min_work(work_per_item) == WORK_PER_CHUNK {
        target_chunks = target_chunks.max(threads.min(len));
    }
    let chunk_size = len.div_ceil(target_chunks).max(1);

    if chunk_size >= len {
        None
    } else {
        Some(chunk_size)
    }
}

#[cfg(feature = "parallel")]
#[inline]
pub fn plan_parallel_chunk(len: usize, work_per_item: usize) -> Option<usize> {
    if len < 2 || work_per_item == 0 {
        return None;
    }
    let total_work = len.saturating_mul(work_per_item);
    if total_work < min_work(work_per_item) {
        return None;
    }
    let threads = rayon::current_num_threads();
    plan_chunks_with_threads(len, work_per_item, threads)
}

#[inline]
pub fn try_for_each_chunk_1<T, U, E, F>(
    input: &[T],
    out: &mut [U],
    out_stride: usize,
    work_per_item: usize,
    f: F,
) -> Result<(), E>
where
    T: Sync,
    U: Send,
    E: Send,
    F: Fn(&[T], &mut [U]) -> Result<(), E> + Sync,
{
    #[cfg(feature = "parallel")]
    if let Some(chunk_size) = plan_parallel_chunk(input.len(), work_per_item) {
        let out_chunk_len = chunk_size * out_stride;
        return input
            .par_chunks(chunk_size)
            .zip(out.par_chunks_mut(out_chunk_len))
            .try_for_each(|(in_chunk, out_chunk)| f(in_chunk, out_chunk));
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (out_stride, work_per_item);
    f(input, out)
}

#[inline]
pub fn try_for_each_chunk_2<T1, T2, U, E, F>(
    in1: &[T1],
    in2: &[T2],
    out: &mut [U],
    out_stride: usize,
    work_per_item: usize,
    f: F,
) -> Result<(), E>
where
    T1: Sync,
    T2: Sync,
    U: Send,
    E: Send,
    F: Fn(&[T1], &[T2], &mut [U]) -> Result<(), E> + Sync,
{
    #[cfg(feature = "parallel")]
    if let Some(chunk_size) = plan_parallel_chunk(in1.len(), work_per_item) {
        let out_chunk_len = chunk_size * out_stride;
        return in1
            .par_chunks(chunk_size)
            .zip(in2.par_chunks(chunk_size))
            .zip(out.par_chunks_mut(out_chunk_len))
            .try_for_each(|((c1, c2), out_chunk)| f(c1, c2, out_chunk));
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (out_stride, work_per_item);
    f(in1, in2, out)
}

#[inline]
pub fn try_for_each_indexed_chunk_mut<U, E, F>(
    count: usize,
    out: &mut [U],
    out_stride: usize,
    work_per_item: usize,
    f: F,
) -> Result<(), E>
where
    U: Send,
    E: Send,
    F: Fn(usize, &mut [U]) -> Result<(), E> + Sync,
{
    if count == 0 {
        return Ok(());
    }
    #[cfg(feature = "parallel")]
    if out_stride > 0 {
        if let Some(chunk_size) = plan_parallel_chunk(count, work_per_item) {
            let out_chunk_len = chunk_size * out_stride;
            return out
                .par_chunks_mut(out_chunk_len)
                .enumerate()
                .try_for_each(|(chunk_idx, out_chunk)| f(chunk_idx * chunk_size, out_chunk));
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (out_stride, work_per_item);
    f(0, out)
}

#[cfg(feature = "diff")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn try_for_each_indexed_chunk_mut_2<U1, U2, E, F>(
    count: usize,
    out1: &mut [U1],
    stride1: usize,
    out2: &mut [U2],
    stride2: usize,
    work_per_item: usize,
    f: F,
) -> Result<(), E>
where
    U1: Send,
    U2: Send,
    E: Send,
    F: Fn(usize, &mut [U1], &mut [U2]) -> Result<(), E> + Sync,
{
    if count == 0 {
        return Ok(());
    }
    #[cfg(feature = "parallel")]
    if stride1 > 0 && stride2 > 0 {
        if let Some(chunk_size) = plan_parallel_chunk(count, work_per_item) {
            return out1
                .par_chunks_mut(chunk_size * stride1)
                .zip(out2.par_chunks_mut(chunk_size * stride2))
                .enumerate()
                .try_for_each(|(chunk_idx, (c1, c2))| f(chunk_idx * chunk_size, c1, c2));
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (stride1, stride2, work_per_item);
    f(0, out1, out2)
}

#[cfg(feature = "diff")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn try_for_each_indexed_chunk_mut_3<U1, U2, U3, E, F>(
    count: usize,
    out1: &mut [U1],
    stride1: usize,
    out2: &mut [U2],
    stride2: usize,
    out3: &mut [U3],
    stride3: usize,
    work_per_item: usize,
    f: F,
) -> Result<(), E>
where
    U1: Send,
    U2: Send,
    U3: Send,
    E: Send,
    F: Fn(usize, &mut [U1], &mut [U2], &mut [U3]) -> Result<(), E> + Sync,
{
    if count == 0 {
        return Ok(());
    }
    #[cfg(feature = "parallel")]
    if stride1 > 0 && stride2 > 0 && stride3 > 0 {
        if let Some(chunk_size) = plan_parallel_chunk(count, work_per_item) {
            return out1
                .par_chunks_mut(chunk_size * stride1)
                .zip(out2.par_chunks_mut(chunk_size * stride2))
                .zip(out3.par_chunks_mut(chunk_size * stride3))
                .enumerate()
                .try_for_each(|(chunk_idx, ((c1, c2), c3))| {
                    f(chunk_idx * chunk_size, c1, c2, c3)
                });
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (stride1, stride2, stride3, work_per_item);
    f(0, out1, out2, out3)
}

#[cfg(all(test, feature = "diff", feature = "parallel"))]
std::thread_local! {
    pub(crate) static LAST_RANGE_CHUNK_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "diff")]
#[inline]
pub fn try_map_range_chunks<R, E, F>(
    len: usize,
    work_per_item: usize,
    f: F,
) -> Result<Vec<R>, E>
where
    R: Send,
    E: Send,
    F: Fn(usize, usize) -> Result<R, E> + Sync,
{
    #[cfg(feature = "parallel")]
    if let Some(chunk_size) = plan_parallel_chunk(len, work_per_item) {
        let num_chunks = len.div_ceil(chunk_size);
        #[cfg(test)]
        LAST_RANGE_CHUNK_COUNT.set(num_chunks);
        return (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * chunk_size;
                let end = (start + chunk_size).min(len);
                f(start, end)
            })
            .collect();
    }
    #[cfg(not(feature = "parallel"))]
    let _ = work_per_item;
    #[cfg(all(test, feature = "parallel"))]
    LAST_RANGE_CHUNK_COUNT.set(1);
    Ok(vec![f(0, len)?])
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
    fn coarse_tiles_share_workers_across_the_elementwise_threshold() {
        let tile = 44_544;
        for count in [5, 6] {
            assert_eq!(plan_chunks_with_threads(count, tile, 1), None);
            assert_eq!(plan_chunks_with_threads(count, tile, 2), Some(3));
            assert_eq!(plan_chunks_with_threads(count, tile, 4), Some(2));
        }
        assert_eq!(plan_chunks_with_threads(2, tile, 4), None);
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
