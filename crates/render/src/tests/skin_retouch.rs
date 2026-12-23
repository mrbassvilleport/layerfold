//! Skin Retouch passes its input through until its trained models are installed: the layer
//! cache (kept on disk across runs) must not serve that pass-through once they are.

use std::sync::Arc;

use effectcraft_effects::skin_retouch::{self, segment};
use segment::selfie::{CLASSES, FACE_SKIN, SIZE, SkinClasses, SkinModel};

use super::*;
use crate::{EvalCtx, LayerCache, NoFootage, RenderOpts, Renderer};

/// Calls every pixel face skin.
struct AllSkin;

impl SkinModel for AllSkin {
    fn info(&self) -> &'static segment::ModelInfo {
        &segment::SELFIE_MULTICLASS
    }
    fn classes(&self, _: &[[f32; 3]], _: usize, _: usize, _: [usize; 4]) -> segment::Result<SkinClasses> {
        let mut data = vec![0u8; CLASSES * SIZE * SIZE];
        data[FACE_SKIN * SIZE * SIZE..(FACE_SKIN + 1) * SIZE * SIZE].fill(255);
        Ok(SkinClasses { data })
    }
}

/// Empties the process-wide model slot when the test ends, even when it fails.
struct Slot;

impl Drop for Slot {
    fn drop(&mut self) {
        skin_retouch::set_models(None, None);
    }
}

#[test]
fn the_layer_cache_key_follows_the_installed_models() {
    let (mut p, cid, comp) = setup();
    let mut l = solid(&mut p, &comp, [0.8, 0.6, 0.5], 200, 100);
    add_effect_200(&mut p, &mut l, skin_retouch::ID, &[]);
    p.comp_mut(cid).unwrap().layers.push(l);
    let key = |p: &Project| {
        let c = p.comp(cid).unwrap();
        crate::cache::layer_key(&EvalCtx::new(p, cid, c, Tick::ZERO), &c.layers[0], 1.0, false, false).unwrap()
    };
    let cache = LayerCache::default();
    let render = |p: &Project| {
        let mut r = Renderer::new(p, &NoFootage, RenderOpts::default());
        r.cache = Some(&cache);
        let _ = r.comp_frame(cid, Tick::ZERO);
    };
    let _slot = Slot;
    skin_retouch::set_models(None, None);
    let empty = key(&p);
    render(&p);
    let entries = cache.stats().entries;
    assert!(entries >= 1);
    skin_retouch::set_models(None, Some(Arc::new(AllSkin)));
    let filled = key(&p);
    assert_ne!(empty, filled, "the pass-through and the retouched layer must not share an entry");
    let hits = cache.stats().hits;
    render(&p);
    assert_eq!(cache.stats().hits, hits, "the pass-through cached while the models were missing is not served");
    assert_eq!(key(&p), filled, "the key is stable while the models stay");
    skin_retouch::set_models(None, None);
    assert_eq!(key(&p), empty, "removing the models goes back to the pass-through's key");
    // Another effect's key does not depend on the models.
    let (mut q, qid, qcomp) = setup();
    let mut l = solid(&mut q, &qcomp, [0.8, 0.6, 0.5], 200, 100);
    add_effect_200(&mut q, &mut l, "ec.blur.gaussian", &[]);
    q.comp_mut(qid).unwrap().layers.push(l);
    let other = |q: &Project| {
        let c = q.comp(qid).unwrap();
        crate::cache::layer_key(&EvalCtx::new(q, qid, c, Tick::ZERO), &c.layers[0], 1.0, false, false).unwrap()
    };
    let before = other(&q);
    skin_retouch::set_models(None, Some(Arc::new(AllSkin)));
    assert_eq!(other(&q), before);
}
