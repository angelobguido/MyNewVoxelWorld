struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) in_vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    
    // Esta matemática gera os seguintes pontos:
    // Index 0: (-1, -1) -> UV (0, 1)
    // Index 1: ( 3, -1) -> UV (2, 1)
    // Index 2: (-1,  3) -> UV (0, -1)
    
    let x = f32(i32(in_vertex_index & 1u) << 2u) - 1.0;
    let y = f32(i32(in_vertex_index & 2u) << 1u) - 1.0;

    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    
    // Mapeia as coordenadas para UV (0.0 a 1.0 na área visível)
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    
    return out;
}

@group(0) @binding(0) var t_diffuse: texture_2d<f32>;
@group(0) @binding(1) var s_diffuse: sampler;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // textureSample vai ler a imagem gerada pelo seu Raytracer
    return textureSample(t_diffuse, s_diffuse, in.uv);
}