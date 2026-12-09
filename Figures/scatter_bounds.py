"""Bake panel-b scatter clipping into vector geometry for SVG ungrouping."""
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
from matplotlib.collections import PathCollection


def bake_panel_b(fig):
    """Preserve data centres; replace clip-dependent symbols by bounded paths."""
    ax=fig.axes[1]
    fig.canvas.draw()
    bounds=ax.bbox.frozen()
    inverse=ax.transData.inverted()
    original_limits=[list(ax.get_xlim()),list(ax.get_ylim())]
    count=0;clipped_count=0;violations=[]
    for collection in list(ax.collections):
        if not isinstance(collection,PathCollection):continue
        offsets=np.asarray(collection.get_offsets(),dtype=float)
        centres=collection.get_offset_transform().transform(offsets)
        paths=collection.get_paths()
        transforms=collection.get_transforms()
        faces=collection.get_facecolors();edges=collection.get_edgecolors()
        widths=collection.get_linewidths()
        for i,(cx,cy) in enumerate(centres):
            matrix=transforms[i%len(transforms)]
            trans=Affine2D(matrix)+collection.get_transform()+Affine2D().translate(cx,cy)
            symbol=paths[i%len(paths)].transformed(trans)
            width=float(widths[i%len(widths)])
            # Account for stroke width as well as the fill boundary.
            pad=width*fig.dpi/72/2+1e-6
            safe=bounds.padded(-pad)
            box=symbol.get_extents()
            crosses=(box.x0<safe.x0 or box.x1>safe.x1 or box.y0<safe.y0 or box.y1>safe.y1)
            if crosses:
                symbol=symbol.clip_to_bbox(safe,inside=True)
                clipped_count+=1
            if not len(symbol.vertices):raise RuntimeError('A source marker was unexpectedly removed.')
            extent=symbol.get_extents()
            if (extent.x0-pad<bounds.x0-1e-5 or extent.x1+pad>bounds.x1+1e-5 or
                extent.y0-pad<bounds.y0-1e-5 or extent.y1+pad>bounds.y1+1e-5):
                violations.append(i)
            patch=PathPatch(symbol.transformed(inverse),transform=ax.transData,
                            facecolor=faces[i%len(faces)] if len(faces) else 'none',
                            edgecolor=edges[i%len(edges)] if len(edges) else 'none',
                            linewidth=width,zorder=collection.get_zorder(),clip_on=False)
            patch.set_gid(f'panel_b_marker_{count:04d}')
            ax.add_patch(patch)
            count+=1
        collection.remove()
    assert count==770 and not violations
    assert original_limits==[list(ax.get_xlim()),list(ax.get_ylim())]
    return {'markers_retained':count,'boundary_markers_baked':clipped_count,
            'overflow_after_ungroup':len(violations),'limits_unchanged':True,
            'raw_data_centres_shifted':False,'depends_on_svg_clip_path':False}
