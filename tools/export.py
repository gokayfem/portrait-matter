"""Re-use the kit's dispatcher to sample the sculpture and bake per-vertex visibility."""

import zipfile, subprocess, pathlib, os

root = pathlib.Path(__file__).resolve().parents[1]
os.chdir(root)
tmp = root / "_cache"
tmp.mkdir(exist_ok=True)
host = zipfile.ZipFile("original/Portrait-GLSL.zip").read("Portrait/mac.mm").decode()
src = pathlib.Path("original/Portrait.glsl").read_text()
# Imprint the aperture of the iris on the cast. Keep the lids and original axis.
src = src.replace(
    "p = vec3(x, y, eyeZ(x, y));",
    """p = vec3(x, y, eyeZ(x, y));
        vec3 a = vision(side);
        vec3 q = p-pole(side)+vec3(side<0.?.4:0.,0,0);
        float d = length(q-dot(q,a)*a);
        p -= a*(.37*g((d-5.07)/.38)+.34*(1.-S(2.,5.,d))+.68*(1.-S(1.31,2.12,d)));""",
)
src = (
    src[: src.index("void main() {", src.index("Pixel trace("))]
    + """
void main(){
 int k=index1D(); if(k>=camera.w)return;
 Vertex q=fetchVertex(uint(k)); vec3 n=normalize(q.n.xyz); uint seed=hash(uint(k));
 vec3 p=q.p+n*.09;
 float a=0.,b=0.;
 for(int i=0;i<160;i++){
    vec3 d=hemi(n,seed);
    float hit=block(p,d,125.);
    a+=exp(-hit/17.);
    b+=exp(-hit/2.6);
 }
 accum[k].diff=vec4(1.-a/160.,1.-b/160.,0.,0.);
}
"""
    + src[src.index("#elif PASS == 3") :]
)
host = (
    host.replace("quick ? 720 : 1600, quick ? 720 : 1600", "540, 610")
    .replace("208, 88", "104, 44")
    .replace("304, 176", "116, 74")
    .replace("256, 100", "112, 32")
    .replace("216, 150", "86, 58")
)
host = host.replace(
    "auto verts = buf(nv * 32ull), inds = buf(nt * 12ull);",
    """bool bake=argc>1;
        if(bake){scanf("%d%d",&nv,&nt);}
        auto verts = buf(nv*32ull,true), inds = buf(nt*12ull,true);
        if(bake){
            FILE *f = fopen("packed","rb");
            if(fread(verts.contents,32,nv,f)!=nv || fread(inds.contents,12,nt,f)!=nt)return 5;
            fclose(f);
        }
        """,
).replace(
    'for (auto name : {"points", "connect"})',
    'if(!bake) for (auto name : {"points", "connect"})',
)
host = host.replace(
    "auto geo =",
    """if(!bake){
            FILE *f=fopen("surface","wb");
            fwrite(verts.contents,32,nv,f);fclose(f);
            for(auto g:grids)printf("%d %d %d %d\\n",g.id,g.w,g.h,g.v);
            return 0;
        }
        auto geo =""",
)
(tmp / "export.mm").write_text(host)
(tmp / "cast.glsl").write_text(src)
os.chdir(tmp)
os.makedirs("build", exist_ok=True)
for i in range(4):
    subprocess.run(
        [
            "glslangValidator",
            "-V",
            "--target-env",
            "vulkan1.2",
            "-S",
            "comp",
            "-DPASS=" + str(i),
            "cast.glsl",
            "-o",
            f"build/{i}.spv",
        ],
        check=True,
    )
subprocess.run(
    "xcrun clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation -framework ImageIO -framework CoreGraphics -framework Metal export.mm -o export".split(),
    check=True,
)
subprocess.run(["./export"], stdout=open("grids", "w"), check=True)
