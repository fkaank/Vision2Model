"""Geometry diagnostics and CPU-only previews; never alters the exported mesh."""
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageOps


def prepare_image(path, mask=None):
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert('RGBA')
    if mask is not None:
        with Image.open(mask) as im:
            alpha = im.convert('L')
        if image.size != alpha.size:
            raise ValueError(f'Mask size {alpha.size} differs from image {image.size}')
        image.putalpha(alpha)
    bbox = image.getchannel('A').getbbox()
    if bbox is None or bbox[2]-bbox[0] < 2 or bbox[3]-bbox[1] < 2:
        raise ValueError('Empty or degenerate alpha mask')
    return image


def validate_mesh(mesh):
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError('Expected one triangle mesh')
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if len(v) < 3 or len(f) < 1 or not np.isfinite(v).all():
        raise ValueError('Empty or non-finite geometry')
    if f.ndim != 2 or f.shape[1] != 3 or f.min() < 0 or f.max() >= len(v):
        raise ValueError('Invalid triangle indices')
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError('Mesh has no finite surface area')
    areas = mesh.area_faces
    return {'vertices': len(v), 'faces': len(f), 'bounds': mesh.bounds.tolist(),
            'extents': mesh.extents.tolist(), 'surface_area': float(mesh.area),
            'watertight': bool(mesh.is_watertight), 'winding_consistent': bool(mesh.is_winding_consistent),
            'is_volume': bool(mesh.is_volume), 'body_count': int(mesh.body_count),
            'degenerate_faces': int(np.count_nonzero(areas <= 1e-15)),
            'volume': float(mesh.volume) if mesh.is_volume else None,
            'units': 'model coordinates; no physical calibration'}


def export_mesh(mesh, out):
    out = Path(out)
    result = {}
    for ext in ('glb','obj','stl'):
        p = out / f'model.{ext}'
        mesh.export(str(p))
        reloaded = trimesh.load(str(p), force='mesh', process=True)
        props = validate_mesh(reloaded)
        if props['faces'] != len(mesh.faces):
            raise ValueError(f'{ext} export changed face count')
        if not np.allclose(reloaded.bounds, mesh.bounds, rtol=1e-5, atol=1e-6):
            raise ValueError(f'{ext} export changed bounds')
        result[ext] = {'bytes': p.stat().st_size, 'reimport': props}
    return result


def render_view(mesh, direction, size=400):
    # Orthographic painter preview, not a quantitative silhouette metric.
    d = np.array(direction, dtype=float); d /= np.linalg.norm(d)
    up = np.array([0.,1.,0.]) if abs(d[2]) > .9 else np.array([0.,0.,1.])
    right = np.cross(up,d); right /= np.linalg.norm(right)
    up = np.cross(d,right)
    v = np.asarray(mesh.vertices) - mesh.bounds.mean(axis=0)
    scale = size*.78 / max(float(np.linalg.norm(mesh.extents)), 1e-12)
    xy = np.column_stack((v@right, -(v@up)))*scale + size/2
    faces = np.asarray(mesh.faces)
    depth = (v@d)[faces].mean(axis=1)
    normals = mesh.face_normals
    light = d*.7 + up*.5 - right*.35; light /= np.linalg.norm(light)
    shade = np.clip(.35 + .65*np.maximum(0,normals@light), .35, 1)
    image = Image.new('RGB',(size,size),(241,244,248)); draw=ImageDraw.Draw(image)
    coords = xy[faces].astype(int)
    colors = (np.array([183,195,210])[None,:]*shade[:,None]).astype(int)
    for i in np.argsort(depth):
        draw.polygon([tuple(p) for p in coords[i]],fill=tuple(colors[i]))
    return image


def render_review(mesh, out):
    out=Path(out)
    # Decimate only the preview when possible; preserve raw exports.
    preview_mesh=mesh
    if len(mesh.faces)>100000:
        try:
            import pymeshlab as ml
            ms=ml.MeshSet(); ms.add_mesh(ml.Mesh(vertex_matrix=np.asarray(mesh.vertices),face_matrix=np.asarray(mesh.faces)))
            ms.apply_filter('meshing_decimation_quadric_edge_collapse', targetfacenum=100000, preservetopology=True)
            m=ms.current_mesh(); preview_mesh=trimesh.Trimesh(m.vertex_matrix(),m.face_matrix(),process=False)
            validate_mesh(preview_mesh)
        except Exception as exc:
            print(f'Preview decimation unavailable; rendering original: {exc}',flush=True)
            preview_mesh=mesh
    views=[('Oblique',(1,-1,0.7)),('Opposite',(-1,1,0.7)),('X+',(1,0,0)),('Y-',(0,-1,0)),('Z+',(0,0,1)),('Z-',(0,0,-1))]
    sheet=Image.new('RGB',(1200,848),'white'); draw=ImageDraw.Draw(sheet)
    for i,(label,direction) in enumerate(views):
        im=render_view(preview_mesh,direction)
        if i==0: im.save(out/'preview.png')
        x=(i%3)*400; y=(i//3)*424
        sheet.paste(im,(x,y+24)); draw.text((x+10,y+5),label,fill='black')
    sheet.save(out/'review_views.png')
    return {'method':'CPU orthographic painter preview; not pixel-accurate occlusion', 'rendered_faces':len(preview_mesh.faces)}
