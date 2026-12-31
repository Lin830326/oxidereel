use crate::timeline::{FilmSpec, LayerSpec, SceneSpec, TemplateSpec};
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
    if !invoking.id.is_empty() && !props.contains_key("id") {
        props.insert("id".to_string(), Value::String(invoking.id.clone()));
    }

    let mut result = Vec::new();

    if !tpl.scenes.is_empty() {
        let single = tpl.scenes.len() == 1;
        for raw_scene in &tpl.scenes {
            let substituted = substitute_value(raw_scene, &props)?;
            let mut child: SceneSpec = serde_json::from_value(substituted).map_err(|e| {
                format!("Failed to deserialize scene from template '{tpl_name}': {e}")
            })?;

            if child.duration <= 0.0 {
                if let Some(d) = tpl.duration {
                    child.duration = d;
                } else if invoking.duration > 0.0 {
                    child.duration = invoking.duration;
                }
            }
            if child.id.is_empty() && !invoking.id.is_empty() {
                child.id = invoking.id.clone();
            }
            if single {
                for (k, v) in &invoking.params {
                    child.params.insert(k.clone(), *v);
                }
                child.overlays.extend(invoking.overlays.iter().cloned());
                child.layers.extend(invoking.layers.iter().cloned());
                child.subtitles.extend(invoking.subtitles.iter().cloned());
                if child.transition.is_none() {
                    child.transition = invoking.transition.clone();
                }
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
        tpl_layers.extend(concrete.layers);
        concrete.layers = expand_layer_list(templates, tpl_layers, stack, depth + 1)?;
        result.push(concrete);
    }

    stack.pop();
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
        if !id.is_empty() && !props.contains_key("id") {
            props.insert("id".to_string(), Value::String(id.clone()));
        }
    }

    let mut out = Vec::new();
    for raw_layer in &tpl.layers {
        let substituted = substitute_value(raw_layer, &props)?;
        let mut child: LayerSpec = serde_json::from_value(substituted).map_err(|e| {
            format!("Failed to deserialize layer from template '{tpl_name}': {e}")
        })?;

        if child.parent.is_none() && invoking.parent.is_some() {
            child.parent = invoking.parent.clone();
        }
        if invoking.z_index != 0 {
            child.z_index += invoking.z_index;
        }
        if invoking.start != 0.0 {
            child.start += invoking.start;
            if let Some(e) = child.end {
                child.end = Some(e + invoking.start);
            }
        }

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
                    return Ok(bound.clone());
                }
                if let Some(default_val) = map.get("default") {
                    return substitute_value(default_val, props);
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
    let mut rest = input;

    while let Some(open_idx) = rest.find("{{") {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 2..];
        let close_idx = after_open
            .find("}}")
            .ok_or_else(|| format!("Unclosed template placeholder in '{input}'"))?;
        let key = after_open[..close_idx].trim();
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
        rest = &after_open[close_idx + 2..];
    }
    out.push_str(rest);
    Ok(out)
}
