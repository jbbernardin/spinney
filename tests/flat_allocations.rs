mod common;

use common::{model, tree};
use spinney::{Flat, Predictor};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

struct CountingAllocator;

thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

// SAFETY: All requests are forwarded unchanged to System. The thread-local
// counter uses constant initialization and does not allocate or unwind.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNT.try_with(|count| {
            if let Some(n) = count.get() {
                count.set(Some(n.saturating_add(1)));
            }
        });
        // SAFETY: The caller supplies a valid allocation layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: System allocated this pointer with the supplied layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn first_and_repeated_predictions_do_not_allocate() {
    let text = model(
        "binary sigmoid:1",
        &[
            tree("0 1", "0 1", "10 4", "1 -1", "-2 -3", "1 2 3"),
            tree("1", "1", "2", "-1", "-2", "-1 1"),
        ],
    );
    let flat = text.parse::<Flat>().unwrap();
    COUNT.set(Some(0));
    for row in [[f64::NAN, 0.0], [2.0, 1.0], [-1.0, 0.5]] {
        black_box(flat.predict_raw(black_box(&row)).unwrap());
        black_box(flat.predict(black_box(&row)).unwrap());
    }
    let allocations = COUNT.replace(None);
    assert_eq!(allocations, Some(0));
}
