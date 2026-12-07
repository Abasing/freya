use std::{
    cell::RefCell,
    time::{
        Duration,
        Instant,
    },
};

const SLOW_FRAME: Duration = Duration::from_millis(40);
const MAX_SLOW_LOGS: u32 = 400;
const SUMMARY_EVERY: u64 = 600;

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Update,
    Layout,
}

pub(crate) struct DriverStages {
    pub(crate) record: Duration,
    pub(crate) flush: Duration,
    pub(crate) present: Duration,
    pub(crate) wait: Duration,
    pub(crate) readback: bool,
    pub(crate) cache_bytes_before: usize,
    pub(crate) cache_bytes_after: usize,
    pub(crate) cache_count_before: usize,
    pub(crate) cache_count_after: usize,
}

#[derive(Default, Clone, Copy)]
struct Stages {
    update: Duration,
    update_calls: u32,
    layout: Duration,
    record: Duration,
    flush: Duration,
    present: Duration,
    wait: Duration,
}

impl Stages {
    fn work(&self) -> Duration {
        self.update + self.layout + self.record + self.flush + self.present
    }

    fn max(&mut self, other: &Stages) {
        self.update = self.update.max(other.update);
        self.layout = self.layout.max(other.layout);
        self.record = self.record.max(other.record);
        self.flush = self.flush.max(other.flush);
        self.present = self.present.max(other.present);
        self.wait = self.wait.max(other.wait);
    }

    fn add(&mut self, other: &Stages) {
        self.update += other.update;
        self.update_calls += other.update_calls;
        self.layout += other.layout;
        self.record += other.record;
        self.flush += other.flush;
        self.present += other.present;
        self.wait += other.wait;
    }
}

#[derive(Default)]
struct Timing {
    frames: u64,
    current: Stages,
    window_total: Stages,
    window_max: Stages,
    window_frames: u32,
    window_slow: u32,
    window_started: Option<Instant>,
    last_frame_end: Option<Instant>,
    window_max_gap: Duration,
    slow_logs: u32,
    programs: [u32; 3],
}

thread_local! {
    static TIMING: RefCell<Timing> = RefCell::new(Timing::default());
}

fn ms(duration: Duration) -> String {
    format!("{:.2}", duration.as_secs_f64() * 1000.0)
}

pub(crate) fn add(stage: Stage, duration: Duration) {
    TIMING.with_borrow_mut(|timing| match stage {
        Stage::Update => {
            timing.current.update += duration;
            timing.current.update_calls += 1;
        }
        Stage::Layout => timing.current.layout += duration,
    });
}

pub(crate) fn end_frame(stages: DriverStages) {
    TIMING.with_borrow_mut(|timing| {
        let now = Instant::now();
        let mut frame = std::mem::take(&mut timing.current);
        #[cfg(all(target_os = "windows", target_arch = "x86_64", feature = "gpu"))]
        let programs = crate::drivers::gl_program_cache::take_counts();
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64", feature = "gpu")))]
        let programs = [0; 3];
        for (total, count) in timing.programs.iter_mut().zip(programs) {
            *total += count;
        }
        frame.record = stages.record;
        frame.flush = stages.flush;
        frame.present = stages.present;
        frame.wait = stages.wait;

        timing.frames += 1;
        timing.window_frames += 1;
        timing.window_started.get_or_insert(now);
        let gap = timing
            .last_frame_end
            .map(|last| now - last)
            .unwrap_or_default();
        timing.last_frame_end = Some(now);
        timing.window_max_gap = timing.window_max_gap.max(gap);
        timing.window_total.add(&frame);
        timing.window_max.max(&frame);

        if frame.work() >= SLOW_FRAME {
            timing.window_slow += 1;
            if timing.slow_logs < MAX_SLOW_LOGS {
                timing.slow_logs += 1;
                tracing::info!(
                    frame = timing.frames,
                    work_ms = ms(frame.work()),
                    update_ms = ms(frame.update),
                    update_calls = frame.update_calls,
                    layout_ms = ms(frame.layout),
                    record_ms = ms(frame.record),
                    flush_ms = ms(frame.flush),
                    present_ms = ms(frame.present),
                    wait_ms = ms(frame.wait),
                    gap_ms = ms(gap),
                    readback = stages.readback,
                    cache_bytes_before = stages.cache_bytes_before,
                    cache_bytes_after = stages.cache_bytes_after,
                    cache_count_before = stages.cache_count_before,
                    cache_count_after = stages.cache_count_after,
                    program_hits = programs[0],
                    program_misses = programs[1],
                    program_stores = programs[2],
                    "Slow frame timing"
                );
            }
        }

        if !timing.frames.is_multiple_of(SUMMARY_EVERY) && timing.frames != 10 {
            return;
        }
        let frames = timing.window_frames.max(1);
        let elapsed = timing
            .window_started
            .map(|started| now - started)
            .unwrap_or_default();
        let total = timing.window_total;
        let max = timing.window_max;
        tracing::info!(
            frames = timing.frames,
            window_frames = timing.window_frames,
            window_secs = format!("{:.1}", elapsed.as_secs_f64()),
            slow_frames = timing.window_slow,
            avg_update_ms = ms(total.update / frames),
            avg_layout_ms = ms(total.layout / frames),
            avg_record_ms = ms(total.record / frames),
            avg_flush_ms = ms(total.flush / frames),
            avg_present_ms = ms(total.present / frames),
            avg_wait_ms = ms(total.wait / frames),
            max_update_ms = ms(max.update),
            max_layout_ms = ms(max.layout),
            max_record_ms = ms(max.record),
            max_flush_ms = ms(max.flush),
            max_present_ms = ms(max.present),
            max_gap_ms = ms(timing.window_max_gap),
            readback = stages.readback,
            cache_bytes = stages.cache_bytes_after,
            total_program_hits = timing.programs[0],
            total_program_misses = timing.programs[1],
            total_program_stores = timing.programs[2],
            "Frame timing summary"
        );
        timing.window_total = Stages::default();
        timing.window_max = Stages::default();
        timing.window_frames = 0;
        timing.window_slow = 0;
        timing.window_started = Some(now);
        timing.window_max_gap = Duration::ZERO;
    });
}
