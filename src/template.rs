use crate::animation::AnimatableF32;
use crate::timeline::{BlendMode, FilmSpec, LayerSpec, SceneSpec, TemplateSpec};
use serde_json::{Map, Value};
use std::collections::HashMap;

pub const MAX_TEMPLATE_DEPTH: usize = 16;

/// Expand all scene-level and layer-level template invocations in `spec`.
/// Detects cycles and enforces `MAX_TEMPLATE_DEPTH = 16`.
pub fn expand_templates(spec: &mut FilmSpec) -> Result<(), String> {
    let templates = spec.templates.clone();
    let original_scenes = std::mem::take(&mut spec.scenes);
    let mut expanded_scenes = Vec::with_capacity(original_scenes.len());
    let mut stack = Vec::new();

    for mut scene in original_scenes {
        if let Some(tpl_name) = scene.template.clone() {
            let mut out = expand_scene_template(&templates, &tpl_name, &scene, &mut stack, 0)?;
            expanded_scenes.append(&mut out);
        } else {
            scene.layers = expand_layer_list(&templates, scene.layers, &mut stack, 0)?;
            expanded_scenes.push(scene);
        }
    }

    spec.scenes = expanded_scenes;
    Ok(())
}

fn expand_scene_template(
    templates: &HashMap<String, TemplateSpec>,
    tpl_name: &str,
    invoking: &SceneSpec,
    stack: &mut Vec<String>,
    depth: usize,
) -> Result<Vec<SceneSpec>, String> {
    if depth >= MAX_TEMPLATE_DEPTH {
        return Err(format!(
            "Template expansion exceeded max depth ({MAX_TEMPLATE_DEPTH}) at '{tpl_name}'"
        ));
    }
    if stack.iter().any(|s| s == tpl_name) {
        return Err(format!(
            "Template cycle detected: {} -> {tpl_name}",
            stack.join(" -> ")
        ));
    }
    let tpl = templates
        .get(tpl_name)
        .ok_or_else(|| format!("Unknown template '{tpl_name}'"))?;

    stack.push(tpl_name.to_string());

    let mut props = tpl.params.clone();
    for (k, v) in &invoking.input_props {
        props.insert(k.clone(), v.clone());
    }
    // Caller-specified `scene.id` overrides template default `tpl.params["id"]`,
    // while explicit `invoking.input_props["id"]` still takes highest precedence.
    if !invoking.id.is_empty() && !invoking.input_props.contains_key("id") {
        props.insert("id".to_string(), Value::String(invoking.id.clone()));
    }

    let mut result = Vec::new();

    if !tpl.scenes.is_empty() {
        let count = tpl.scenes.len();
        let single = count == 1;
        for (idx, raw_scene) in tpl.scenes.iter().enumerate() {
            let substituted = substitute_value(raw_scene, &props)?;
            let mut child: SceneSpec = serde_json::from_value(substituted).map_err(|e| {
                format!("Failed to deserialize scene from template '{tpl_name}': {e}")
            })?;

            // Consistent duration precedence: caller `invoking.duration` > child explicit > `tpl.duration`.
            if single && invoking.duration > 0.0 {
                child.duration = invoking.duration;
            } else if child.duration <= 0.0 {
                if invoking.duration > 0.0 {
                    child.duration = invoking.duration;
                } else if let Some(d) = tpl.duration {
                    child.duration = d;
                }
            }

            if child.id.is_empty() && !invoking.id.is_empty() {
                child.id = if single {
                    invoking.id.clone()
                } else {
                    format!("{}_{}", invoking.id, idx)
                };
            }

            // Merge caller scene-level parameters and attributes across expanded scenes.
            for (k, v) in &invoking.params {
                child.params.insert(k.clone(), *v);
            }
            if invoking.crt_strength.is_some() {
                child.crt_strength = invoking.crt_strength;
            }
            if idx == 0 {
                child.overlays.extend(invoking.overlays.iter().cloned());
                child.subtitles.extend(invoking.subtitles.iter().cloned());
            }
            if idx + 1 == count && invoking.transition.is_some() {
                child.transition = invoking.transition.clone();
            }

            if let Some(nested_tpl) = child.template.clone() {
                let mut nested =
                    expand_scene_template(templates, &nested_tpl, &child, stack, depth + 1)?;
                result.append(&mut nested);
            } else {
                child.layers = expand_layer_list(templates, child.layers, stack, depth + 1)?;
                result.push(child);
            }
        }
    } else {
        let mut concrete = invoking.clone();
        concrete.template = None;
        if concrete.duration <= 0.0 {
            if let Some(d) = tpl.duration {
                concrete.duration = d;
            }
        }

        let mut tpl_layers = Vec::with_capacity(tpl.layers.len());
        for raw_layer in &tpl.layers {
            let substituted = substitute_value(raw_layer, &props)?;
            let layer: LayerSpec = serde_json::from_value(substituted).map_err(|e| {
                format!("Failed to deserialize layer from template '{tpl_name}': {e}")
            })?;
            tpl_layers.push(layer);
        }
        // Expand template-owned layers while `tpl_name` is on the cycle stack.
        concrete.layers = expand_layer_list(templates, tpl_layers, stack, depth + 1)?;
        result.push(concrete);
    }

    // Pop `tpl_name` BEFORE expanding caller-owned extra layers so caller layers
    // reusing `tpl_name` do not trigger false-positive cycle errors.
    stack.pop();

    if !invoking.layers.is_empty() {
        let caller_layers = expand_layer_list(templates, invoking.layers.clone(), stack, depth)?;
        if let Some(first) = result.first_mut() {
            first.layers.extend(caller_layers);
        }
    }

    Ok(result)
}

fn expand_layer_list(
    templates: &HashMap<String, TemplateSpec>,
    layers: Vec<LayerSpec>,
    stack: &mut Vec<String>,
    depth: usize,
) -> Result<Vec<LayerSpec>, String> {
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers {
        if let Some(tpl_name) = layer.template.clone() {
            let mut expanded = expand_layer_template(templates, &tpl_name, &layer, stack, depth)?;
            out.append(&mut expanded);
        } else {
            out.push(layer);
        }
    }
    Ok(out)
}

fn anim_is_default(val: &AnimatableF32, def: &AnimatableF32) -> bool {
    match (val, def) {
        (AnimatableF32::Scalar(a), AnimatableF32::Scalar(b)) => (a - b).abs() < 1e-6,
        _ => false,
    }
}

fn merge_invoking_layer_attrs(child: &mut LayerSpec, invoking: &LayerSpec, single: bool) {
    let def = LayerSpec::default();

    if single && child.id.is_none() && invoking.id.is_some() {
        child.id = invoking.id.clone();
    }
    if child.parent.is_none() && invoking.parent.is_some() {
        child.parent = invoking.parent.clone();
    }
    if invoking.z_index != 0 {
        child.z_index += invoking.z_index;
    }
    if !invoking.visible {
        child.visible = false;
    }
    if invoking.mask_only {
        child.mask_only = true;
    }
    if invoking.start != 0.0 {
        child.start += invoking.start;
        if let Some(e) = child.end {
            child.end = Some(e + invoking.start);
        }
    }
    if let Some(inv_end) = invoking.end {
        child.end = Some(match child.end {
            Some(ce) => ce.min(inv_end),
            None => inv_end,
        });
    }
    if (invoking.fade - def.fade).abs() > 1e-6 {
        child.fade = invoking.fade;
    }
    if !anim_is_default(&invoking.x, &def.x) {
        child.x = invoking.x.clone();
    }
    if !anim_is_default(&invoking.y, &def.y) {
        child.y = invoking.y.clone();
    }
    if !anim_is_default(&invoking.width, &def.width) {
        child.width = invoking.width.clone();
    }
    if !anim_is_default(&invoking.height, &def.height) {
        child.height = invoking.height.clone();
    }
    if (invoking.anchor[0] - def.anchor[0]).abs() > 1e-6
        || (invoking.anchor[1] - def.anchor[1]).abs() > 1e-6
    {
        child.anchor = invoking.anchor;
    }
    if !anim_is_default(&invoking.rotation, &def.rotation) {
        child.rotation = invoking.rotation.clone();
    }
    if !anim_is_default(&invoking.scale_x, &def.scale_x) {
        child.scale_x = invoking.scale_x.clone();
    }
    if !anim_is_default(&invoking.scale_y, &def.scale_y) {
        child.scale_y = invoking.scale_y.clone();
    }
    if !anim_is_default(&invoking.opacity, &def.opacity) {
        child.opacity = invoking.opacity.clone();
    }
    if invoking.blend_mode != BlendMode::Normal {
        child.blend_mode = invoking.blend_mode;
    }
    if invoking.mask_layer.is_some() {
        child.mask_layer = invoking.mask_layer.clone();
        child.mask_mode = invoking.mask_mode;
    }
    if invoking.border_radius > 0.0 {
        child.border_radius = invoking.border_radius;
    }
    if invoking.chroma_key.is_some() {
        child.chroma_key = invoking.chroma_key.clone();
    }
    if invoking.filters.is_some() {
        child.filters = invoking.filters.clone();
    }
}

fn expand_layer_template(
    templates: &HashMap<String, TemplateSpec>,
    tpl_name: &str,
    invoking: &LayerSpec,
    stack: &mut Vec<String>,
    depth: usize,
) -> Result<Vec<LayerSpec>, String> {
    if depth >= MAX_TEMPLATE_DEPTH {
        return Err(format!(
            "Template expansion exceeded max depth ({MAX_TEMPLATE_DEPTH}) at '{tpl_name}'"
        ));
    }
    if stack.iter().any(|s| s == tpl_name) {
        return Err(format!(
            "Template cycle detected: {} -> {tpl_name}",
            stack.join(" -> ")
        ));
    }
    let tpl = templates
        .get(tpl_name)
        .ok_or_else(|| format!("Unknown template '{tpl_name}'"))?;

    if tpl.layers.is_empty() && !tpl.scenes.is_empty() {
        return Err(format!(
            "Layer cannot instantiate scene-only template '{tpl_name}'"
        ));
    }

    stack.push(tpl_name.to_string());

    let mut props = tpl.params.clone();
    for (k, v) in &invoking.input_props {
        props.insert(k.clone(), v.clone());
    }
    if let Some(ref id) = invoking.id {
        if !id.is_empty() && !invoking.input_props.contains_key("id") {
            props.insert("id".to_string(), Value::String(id.clone()));
        }
    }

    let single = tpl.layers.len() == 1;
    let mut out = Vec::new();
    for raw_layer in &tpl.layers {
        let substituted = substitute_value(raw_layer, &props)?;
        let mut child: LayerSpec = serde_json::from_value(substituted).map_err(|e| {
            format!("Failed to deserialize layer from template '{tpl_name}': {e}")
        })?;

        merge_invoking_layer_attrs(&mut child, invoking, single);

        if let Some(nested_tpl) = child.template.clone() {
            let mut nested =
                expand_layer_template(templates, &nested_tpl, &child, stack, depth + 1)?;
            out.append(&mut nested);
        } else {
            out.push(child);
        }
    }

    stack.pop();
    Ok(out)
}

fn substitute_value(val: &Value, props: &HashMap<String, Value>) -> Result<Value, String> {
    match val {
        Value::Object(map) => {
            let is_prop_binding = map.contains_key("$prop")
                && (map.len() == 1 || (map.len() == 2 && map.contains_key("default")));
            if is_prop_binding {
                let prop_name = map
                    .get("$prop")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "'$prop' must be a string property name".to_string())?;
                if let Some(bound) = props.get(prop_name) {
                    if !bound.is_null() {
                        return Ok(bound.clone());
                    }
                }
                if let Some(default_val) = map.get("default") {
                    return substitute_value(default_val, props);
                }
                if props.get(prop_name).is_some_and(Value::is_null) {
                    return Ok(Value::Null);
                }
                return Err(format!("Missing template property '{prop_name}'"));
            }

            let mut next = Map::with_capacity(map.len());
            for (k, v) in map {
                next.insert(k.clone(), substitute_value(v, props)?);
            }
            Ok(Value::Object(next))
        }
        Value::Array(arr) => {
            let mut next = Vec::with_capacity(arr.len());
            for item in arr {
                next.push(substitute_value(item, props)?);
            }
            Ok(Value::Array(next))
        }
        Value::String(s) => Ok(Value::String(interpolate_string(s, props)?)),
        other => Ok(other.clone()),
    }
}

fn interpolate_string(input: &str, props: &HashMap<String, Value>) -> Result<String, String> {
    if !input.contains("{{") {
        return Ok(input.to_string());
    }

    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let bytes = input.as_bytes();

    while i < bytes.len() {
        let rest = &input[i..];
        // Escaped literal `\{{` -> emits literal `{{` without placeholder substitution.
        if rest.starts_with(r"\{{") {
            out.push_str("{{");
            i += 3;
            continue;
        }
        // Triple-brace escape `{{{...}}}` -> emits literal `{{...}}`.
        if let Some(after) = rest.strip_prefix("{{{") {
            let close_idx = after
                .find("}}}")
                .ok_or_else(|| format!("Unclosed escaped template braces in '{input}'"))?;
            out.push_str("{{");
            out.push_str(&after[..close_idx]);
            out.push_str("}}");
            i += 3 + close_idx + 3;
            continue;
        }
        if let Some(after) = rest.strip_prefix("{{") {
            let close_idx = after
                .find("}}")
                .ok_or_else(|| format!("Unclosed template placeholder in '{input}'"))?;
            let key = after[..close_idx].trim();
            let val = props
                .get(key)
                .ok_or_else(|| format!("Unknown template placeholder '{{{{{key}}}}}'"))?;
            match val {
                Value::String(s) => out.push_str(s),
                Value::Number(n) => out.push_str(&n.to_string()),
                Value::Bool(b) => out.push_str(&b.to_string()),
                Value::Null => {}
                other => out.push_str(&other.to_string()),
            }
            i += 2 + close_idx + 2;
            continue;
        }
        let ch = rest.chars().next().expect("non-empty slice");
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::{BlendMode, MaskMode};

    fn load_from_str(raw: &str) -> Result<FilmSpec, String> {
        let mut spec: FilmSpec =
            serde_json::from_str(raw).map_err(|e| format!("Invalid film JSON: {e}"))?;
        expand_templates(&mut spec)?;
        spec.validate()?;
        Ok(spec)
    }

    #[test]
    fn caller_duration_and_id_override_template_defaults() {
        let spec = load_from_str(
            r#"{
                "title": "Precedence Test",
                "templates": {
                    "card": {
                        "duration": 2.0,
                        "params": { "id": "default_id", "title": "Default" },
                        "scenes": [
                            { "id": "{{id}}", "shader": "crystal_field", "overlays": [{ "text": "{{title}}" }] }
                        ]
                    }
                },
                "scenes": [
                    { "id": "custom_hero", "duration": 5.5, "template": "card", "inputProps": { "title": "Hero" } }
                ]
            }"#,
        )
        .expect("template should expand");
        assert_eq!(spec.scenes.len(), 1);
        assert_eq!(spec.scenes[0].id, "custom_hero");
        assert!((spec.scenes[0].duration - 5.5).abs() < 1e-5);
        assert_eq!(spec.scenes[0].overlays[0].text, "Hero");
    }

    #[test]
    fn multi_scene_template_assigns_unique_ids_and_merges_caller_attrs() {
        let spec = load_from_str(
            r#"{
                "title": "Multi-Scene",
                "templates": {
                    "two_step": {
                        "duration": 1.5,
                        "scenes": [
                            { "shader": "crystal_field" },
                            { "shader": "prism_split" }
                        ]
                    }
                },
                "scenes": [
                    {
                        "id": "act1",
                        "template": "two_step",
                        "crt_strength": 0.4,
                        "params": { "exposure": 1.5 },
                        "transition": { "kind": "wipe", "duration": 0.4 },
                        "overlays": [{ "text": "Intro" }]
                    }
                ]
            }"#,
        )
        .expect("multi-scene should expand");
        assert_eq!(spec.scenes.len(), 2);
        assert_eq!(spec.scenes[0].id, "act1_0");
        assert_eq!(spec.scenes[1].id, "act1_1");
        assert_eq!(spec.scenes[0].crt_strength, Some(0.4));
        assert_eq!(spec.scenes[1].crt_strength, Some(0.4));
        assert_eq!(spec.scenes[0].params.get("exposure"), Some(&1.5));
        assert_eq!(spec.scenes[1].params.get("exposure"), Some(&1.5));
        assert_eq!(spec.scenes[0].overlays.len(), 1);
        assert!(spec.scenes[0].transition.is_none());
        assert!(spec.scenes[1].transition.is_some());
    }

    #[test]
    fn layer_template_merges_all_caller_attributes_and_avoids_false_cycle() {
        let spec = load_from_str(
            r#"{
                "title": "Layer Attr Merge & Non-Cycle",
                "templates": {
                    "badge": {
                        "duration": 3.0,
                        "layers": [
                            { "type": "code_card", "code": "fn main() {}" }
                        ]
                    }
                },
                "scenes": [
                    {
                        "id": "s0",
                        "template": "badge",
                        "layers": [
                            {
                                "id": "extra_badge",
                                "template": "badge",
                                "start": 0.5,
                                "end": 2.0,
                                "visible": false,
                                "x": 0.25,
                                "opacity": 0.7,
                                "blend_mode": "screen",
                                "mask_layer": "m0",
                                "mask_mode": "luma",
                                "border_radius": 18.0,
                                "filters": { "blur": 4.0 }
                            },
                            {
                                "id": "m0",
                                "mask_only": true,
                                "type": "code_card",
                                "code": "mask"
                            }
                        ]
                    }
                ]
            }"#,
        )
        .expect("caller-owned layer reusing template name must not trigger false cycle");
        assert_eq!(spec.scenes[0].layers.len(), 3);
        let extra = &spec.scenes[0].layers[1];
        assert_eq!(extra.id.as_deref(), Some("extra_badge"));
        assert!((extra.start - 0.5).abs() < 1e-5);
        assert_eq!(extra.end, Some(2.0));
        assert!(!extra.visible);
        assert!((extra.x.evaluate(0.0, 0.0) - 0.25).abs() < 1e-5);
        assert!((extra.opacity.evaluate(0.0, 0.0) - 0.7).abs() < 1e-5);
        assert_eq!(extra.blend_mode, BlendMode::Screen);
        assert_eq!(extra.mask_layer.as_deref(), Some("m0"));
        assert_eq!(extra.mask_mode, MaskMode::Luma);
        assert!((extra.border_radius - 18.0).abs() < 1e-5);
        assert!((extra.filters.as_ref().unwrap().blur - 4.0).abs() < 1e-5);
    }

    #[test]
    fn null_prop_uses_default_fallback_and_escapes_literal_braces() {
        let spec = load_from_str(
            r#"{
                "title": "Null & Escape Test",
                "templates": {
                    "code_scene": {
                        "params": { "dur": null, "name": "OxideReel" },
                        "scenes": [
                            {
                                "id": "s_esc",
                                "duration": { "$prop": "dur", "default": 4.0 },
                                "shader": "crystal_field",
                                "overlays": [
                                    { "text": "format!(\"\\{{}}\", {{name}}) / {{{raw_tag}}}" }
                                ]
                            }
                        ]
                    }
                },
                "scenes": [
                    { "template": "code_scene", "inputProps": { "dur": null } }
                ]
            }"#,
        )
        .expect("null fallback and escaped braces must succeed");
        assert!((spec.scenes[0].duration - 4.0).abs() < 1e-5);
        assert_eq!(
            spec.scenes[0].overlays[0].text,
            "format!(\"{{\"}}\", OxideReel) / {{raw_tag}}".replace("{{\"}}", "{{}}")
        );
    }
}
