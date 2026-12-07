use std::{
    ffi::c_void,
    fs,
    hash::{
        DefaultHasher,
        Hash,
        Hasher,
    },
    mem::{
        self,
        ManuallyDrop,
    },
    path::PathBuf,
    ptr,
    sync::{
        OnceLock,
        atomic::{
            AtomicU32,
            Ordering,
        },
    },
};

use freya_engine::prelude::{
    Data,
    gpu::ContextOptions,
};

static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();
static CACHE: OnceLock<ProgramCache> = OnceLock::new();
static HITS: AtomicU32 = AtomicU32::new(0);
static MISSES: AtomicU32 = AtomicU32::new(0);
static STORES: AtomicU32 = AtomicU32::new(0);

pub(crate) fn take_counts() -> [u32; 3] {
    [&HITS, &MISSES, &STORES].map(|count| count.swap(0, Ordering::Relaxed))
}

pub(crate) fn set_dir(dir: PathBuf) {
    let _ = CACHE_DIR.set(dir);
}

#[repr(C)]
pub(crate) struct ProgramCache {
    vtable: &'static VTable,
    dir: PathBuf,
}

#[repr(C)]
struct VTable {
    destructor: unsafe extern "C" fn(*mut ProgramCache, u32) -> *mut ProgramCache,
    load: unsafe extern "C" fn(
        *const ProgramCache,
        *mut *mut c_void,
        *const c_void,
    ) -> *mut *mut c_void,
    store: unsafe extern "C" fn(*const ProgramCache, *const c_void, *const c_void),
    store_with_description: unsafe extern "C" fn(*const ProgramCache, *const c_void, *const c_void),
}

static VTABLE: VTable = VTable {
    destructor,
    load,
    store,
    store_with_description: store,
};

unsafe extern "C" fn destructor(this: *mut ProgramCache, _flags: u32) -> *mut ProgramCache {
    this
}

unsafe extern "C" fn load(
    this: *const ProgramCache,
    result: *mut *mut c_void,
    key: *const c_void,
) -> *mut *mut c_void {
    let key = unsafe { borrow_data(key) };
    let bytes = unsafe { &*this }.load(key.as_bytes());
    if bytes.is_some() { &HITS } else { &MISSES }.fetch_add(1, Ordering::Relaxed);
    let data = bytes.map_or(ptr::null_mut(), |bytes| unsafe {
        mem::transmute::<Data, *mut c_void>(Data::new_copy(&bytes))
    });
    unsafe { result.write(data) };
    result
}

unsafe extern "C" fn store(this: *const ProgramCache, key: *const c_void, data: *const c_void) {
    let (key, data) = unsafe { (borrow_data(key), borrow_data(data)) };
    STORES.fetch_add(1, Ordering::Relaxed);
    unsafe { &*this }.store(key.as_bytes(), data.as_bytes());
}

unsafe fn borrow_data(data: *const c_void) -> ManuallyDrop<Data> {
    unsafe { mem::transmute::<*const c_void, ManuallyDrop<Data>>(data) }
}

impl ProgramCache {
    fn path(&self, key: &[u8]) -> PathBuf {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        self.dir.join(format!("{:016x}.bin", hasher.finish()))
    }

    fn load(&self, key: &[u8]) -> Option<Vec<u8>> {
        let mut file = fs::read(self.path(key)).ok()?;
        let key_len = u64::from_le_bytes(file.get(..8)?.try_into().ok()?) as usize;
        if file.get(8..8 + key_len)? != key {
            return None;
        }
        Some(file.split_off(8 + key_len))
    }

    fn store(&self, key: &[u8], data: &[u8]) {
        let path = self.path(key);
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut file = Vec::with_capacity(8 + key.len() + data.len());
        file.extend_from_slice(&(key.len() as u64).to_le_bytes());
        file.extend_from_slice(key);
        file.extend_from_slice(data);
        let result = fs::create_dir_all(&self.dir)
            .and_then(|_| fs::write(&temp, &file))
            .and_then(|_| fs::rename(&temp, &path));
        if let Err(error) = result {
            let _ = fs::remove_file(&temp);
            tracing::warn!(
                "Failed to store a GL program in {}: {error}",
                path.display()
            );
        }
    }
}

pub(crate) fn apply(options: &mut ContextOptions) -> Option<&'static PathBuf> {
    let dir = CACHE_DIR.get()?;
    let cache = CACHE.get_or_init(|| ProgramCache {
        vtable: &VTABLE,
        dir: dir.clone(),
    });
    let options =
        unsafe { &mut *(options as *mut ContextOptions).cast::<skia_bindings::GrContextOptions>() };
    options.fPersistentCache = (cache as *const ProgramCache)
        .cast_mut()
        .cast::<skia_bindings::GrContextOptions_PersistentCache>();
    Some(dir)
}
