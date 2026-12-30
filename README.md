# Portrait Matter

[Explore the live sculpture](https://gokayfem.github.io/portrait-matter/) · [Pull Jelly](https://gokayfem.github.io/portrait-matter/#jelly) · [Break Marble](https://gokayfem.github.io/portrait-matter/#marble) · [Shatter Glass](https://gokayfem.github.io/portrait-matter/#glass)

One GLSL portrait of Leonardo DiCaprio cast in 20 materials. Drag the sculpture, hold a press or tap to break a brittle surface. Drag the background to move the light. Use the arrow keys to switch materials, Space for a centre impact and R to reset. The camera stays in the original front pose. Save the current frame with the download button.

| Behaviour | Materials |
| --- | --- |
| Elastic return | Jelly, Rubber, Foam, Titanium |
| Permanent dents, stretching or flow | Chrome, Gold, Copper, Clay, Wax, Gum |
| Fracture | Glass, Marble, Amethyst, Opal, Jade, Obsidian, Ice, Porcelain, Walnut, Chocolate |

## Leonardo DiCaprio as code

[<img src="original/Poster.jpg" alt="Leonardo DiCaprio as code — watch the build" width="360">](https://gokayfem.github.io/portrait-matter/original/Build.mp4)

[Watch the build](https://gokayfem.github.io/portrait-matter/original/Build.mp4) · [4K portrait](original/Portrait.png) · [Single GLSL source](original/Portrait.glsl) · [Offline render kit](original/Portrait-GLSL.zip)

The film reconstructs the selected portrait in stages. A 0.25 s opening title precedes the 19 s sequence from the kit. The MP4 also contains a cover image. The portrait is an independent study based on the U.S. Department of State photograph taken during the Our Ocean conference on June 17, 2014.

## Run locally

Serve the checkout with `python3 -m http.server 8000` and open [localhost](http://localhost:8000/). The static site needs WebGL 2 and DecompressionStream. It uses no external services or runtime libraries.

- [Original compute shader](original/Portrait.glsl) generates the face, eyes, hair and clothing. The linked kit contains the Vulkan and macOS dispatchers.
- [Cast data](assets/cast.bin) holds quantized positions, normals, occlusion, hair relief, fracture boundaries and indices, generated from the shader. It has no photographic or portrait colour channels.
- [WebGL vertex shader](src/cast.vert) deforms the cast, transforms individual fragments and opens cut faces. [Material shader](src/matter.frag) handles surface optics, studio lights, shadow and far-interface maps. [Studio](src/studio.js) manages picking, passes and small chips.
- [Physics](src/physics.js) integrates the spring field at 120 Hz, including damping, creep and permanent set. Brittle materials break along 3D Voronoi cells, with per-material release thresholds, gravity, spin and bounce. Repeated impacts can penetrate the secondary layer of a thick material.

These are interactive approximations. The soft-body field is tied to the front chart. Refraction uses a camera-space depth search and studio lights. Fracture follows precomputed boundaries, with simplified contact and no full fragment-to-fragment collision solver. Physical constants are tuned for interaction.

## Regenerate the web geometry

This optional step uses a ray-tracing Apple GPU and the toolchain listed in the offline kit, including SPIRV-Cross. The site ships with the resulting mesh.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
python tools/export.py
python tools/cast.py
python tools/pack.py
```

Start from a clean checkout when changing the source. The tools use `_cache/` to reuse strand measurements. The export script reads the original GLSL and dispatcher, samples the parametric grids and adds an occlusion pass. The cast tools integrate strand paths into relief, simplify the surface with meshoptimizer and generate fracture cells.

## Studies

The design draws on [GLSL Studies](https://github.com/gokayfem/glsl-studies), especially [gelatin absorption](https://github.com/gokayfem/glsl-studies/blob/main/materials/lib/04_jelly.glsl), [opal domains](https://github.com/gokayfem/glsl-studies/blob/main/materials/lib/10_opal.glsl), [fracture](https://github.com/gokayfem/glsl-studies/blob/main/sculpt/lib/15_fracture.glsl) and [marble relief](https://github.com/gokayfem/glsl-studies/blob/main/volumes/lib/37_marble_relief.glsl). The interactive renderer and material responses were written for this sculpture.

## Citation

If you use this repository in your work, please cite it using the BibTeX below or the [citation metadata](CITATION.cff). Please also cite any third-party work you use.

Repository maintained by [Gökay Aydoğan](https://www.researchgate.net/profile/Goekay-Aydogan-2) at [fal.ai](https://fal.ai) ([ORCID](https://orcid.org/0000-0002-2343-9433) · [gokay@fal.ai](mailto:gokay@fal.ai)).

<details>
<summary>📚 <i>BibTeX</i></summary>

```bibtex
@misc{aydogan2026portraitmatter,
  author       = {Gökay Aydoğan},
  title        = {{Portrait Matter}},
  year         = {2026},
  howpublished = {\url{https://github.com/gokayfem/portrait-matter}},
  note         = {GitHub repository, fal.ai},
  url          = {https://github.com/gokayfem/portrait-matter}
}
```

</details>
