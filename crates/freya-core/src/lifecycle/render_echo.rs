//! Detects component render passes that write their own scope's state.
//!
//! A component writing to its own state while being rendered re-dirties
//! itself on every pass. When the runner then re-schedules itself because
//! dirty scopes remain, that echo spins the event loop indefinitely and
//! starves the platform paint queue. [`begin_render`]/[`end_render`] frame
//! each component render so the runner can tell that a pending dirty scope
//! is only such an echo.

use std::{
    cell::Cell,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

use crate::scope_id::ScopeId;

thread_local! {
    /// The scope whose render pass is currently running, if any.
    static RENDERING_SCOPE: Cell<Option<ScopeId>> = const { Cell::new(None) };
    /// Whether the currently rendered scope wrote its own state.
    static SELF_WRITE: Cell<bool> = const { Cell::new(false) };
    /// Whether a runner pass (poll + sync) is running on this thread.
    static IN_RUNNER_PASS: Cell<bool> = const { Cell::new(false) };
}

static ECHO_LOGS: AtomicU64 = AtomicU64::new(0);
static RENDER_WRITES: AtomicU64 = AtomicU64::new(0);

/// Start tracking a component render pass. Pass the returned token to [`end_render`].
pub fn begin_render(scope_id: ScopeId) -> (Option<ScopeId>, bool) {
    let previous = (RENDERING_SCOPE.with(Cell::get), SELF_WRITE.with(Cell::get));
    RENDERING_SCOPE.with(|cell| cell.set(Some(scope_id)));
    SELF_WRITE.with(|cell| cell.set(false));
    previous
}

/// End a component render pass. Returns whether the scope wrote its own state
/// during the pass.
pub fn end_render(scope_id: ScopeId, previous: (Option<ScopeId>, bool)) -> bool {
    let wrote = SELF_WRITE.with(Cell::get) && RENDERING_SCOPE.with(Cell::get) == Some(scope_id);
    RENDERING_SCOPE.with(|cell| cell.set(previous.0));
    SELF_WRITE.with(|cell| cell.set(previous.1));
    wrote
}

/// Called from the reactive context update closure when a scope state is written.
pub fn note_write(scope_id: ScopeId) {
    if RENDERING_SCOPE.with(Cell::get) == Some(scope_id) {
        SELF_WRITE.with(|cell| cell.set(true));
    }
}

/// Track whether a runner pass is running, so state writes can tell whether the
/// pass itself (or its self-wake) will schedule the follow-up work.
pub fn set_in_runner_pass(active: bool) {
    IN_RUNNER_PASS.with(|cell| cell.set(active));
}

/// Whether a runner pass is running on this thread.
pub fn in_runner_pass() -> bool {
    IN_RUNNER_PASS.with(Cell::get)
}

/// Sampled diagnosis log for render-echo detections.
pub fn log_echo(scope_id: ScopeId) {
    let n = ECHO_LOGS.fetch_add(1, Ordering::Relaxed);
    if n < 24 || n % 8192 == 0 {
        tracing::warn!(
            "DIAG: scope {scope_id:?} wrote its own state during its render (echo #{n})"
        );
    }
}

/// Sampled diagnosis log naming the type of a state written during a render pass.
pub fn diag_state_notify<T>() {
    if RENDERING_SCOPE.with(Cell::get).is_none() {
        return;
    }
    let n = RENDER_WRITES.fetch_add(1, Ordering::Relaxed);
    if n % 8192 == 0 {
        tracing::warn!(
            "DIAG: state write during render type={} write#{n}",
            std::any::type_name::<T>()
        );
    }
}
