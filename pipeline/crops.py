"""Annotation-guided dense crops, promoted from the dense training notebook.

All positive grid crops remain. Long instances contribute a bounded walk;
small clipped instances contribute containing checkpoints. Coordinates are
deduplicated per drawing, and targets always contain the full drawing union.
"""
import numpy as np

CROP_POLICY = dict(version="annotation-dense-v1", shift=128, max_views=3,
                   small_extra_views=2)


class DenseCropPlanner:
    def __init__(self, tile=256, shift=128, max_views=3, small_extra_views=2):
        if tile <= 0 or shift <= 0 or max_views < 1 or small_extra_views not in (1, 2):
            raise ValueError("Invalid dense crop configuration")
        self.tile = tile
        self.shift = shift
        self.max_views = max_views  # includes the initial view, as in the notebook
        self.small_extra_views = small_extra_views

    def grid_coords(self, shape):
        h,w = shape
        return [(y,x) for y in range(0,h-self.tile+1,self.tile) for x in range(0,w-self.tile+1,self.tile)]

    def instance_coverage(self, obj, coords):
        top,left,bottom,right=obj['box']; best=0; contained=False
        for y,x in coords:
            if bottom<=y or top>=y+self.tile or right<=x or left>=x+self.tile: continue
            contained |= y<=top and x<=left and y+self.tile>=bottom and x+self.tile>=right
            best=max(best,int(obj['mask'][y:y+self.tile,x:x+self.tile].sum()))
        return contained,best/obj['area']

    def clamp_coord(self, y, x, shape):
        h, w = shape
        return (int(np.clip(y, 0, h-self.tile)), int(np.clip(x, 0, w-self.tile)))

    def mass(self, obj, coord, center=False):
        y, x = coord
        if center:
            margin = self.tile//4
            return int(obj['mask'][y+margin:y+self.tile-margin, x+margin:x+self.tile-margin].sum())
        return int(obj['mask'][y:y+self.tile, x:x+self.tile].sum())

    def dense_walk(self, obj):
        """Keep each stride, including the initial view; never exceed self.max_views."""
        top, left, bottom, right = obj['box']
        shape = obj['mask'].shape
        horizontal = right-left >= bottom-top
        if horizontal:
            ys, _ = np.nonzero(obj['mask'][:, left:min(right, left+self.tile)])
            start = self.clamp_coord(round(float(np.median(ys)))-self.tile//2, left, shape)
        else:
            _, xs = np.nonzero(obj['mask'][top:min(bottom, top+self.tile), :])
            start = self.clamp_coord(top, round(float(np.median(xs)))-self.tile//2, shape)
        path = [start]
        covered = np.zeros(shape, dtype=bool)
        for _ in range(self.max_views-1):
            y, x = path[-1]
            covered[y:y+self.tile, x:x+self.tile] = True
            choices = {self.clamp_coord(y+dy, x+dx, shape)
                       for dy in (-self.shift, 0, self.shift) for dx in (-self.shift, 0, self.shift)
                       if dy or dx} - set(path)
            def score(c):
                yy, xx = c
                fresh = int((obj['mask'][yy:yy+self.tile, xx:xx+self.tile].astype(bool)
                             & ~covered[yy:yy+self.tile, xx:xx+self.tile]).sum())
                return fresh, self.mass(obj, c, center=True), self.mass(obj, c)
            choices = [c for c in sorted(choices) if self.mass(obj, c)>0]
            if not choices:
                break
            best = max(choices, key=score)
            if score(best)[0] == 0:
                break
            path.append(best)
        return path

    def small_checkpoints(self, obj, base):
        if self.instance_coverage(obj, base)[0]:
            return []
        top, left, bottom, right = obj['box']
        h, w = obj['mask'].shape
        origin = max(sorted(base), key=lambda c: (self.mass(obj, c), self.mass(obj, c, True)))
        # Closest containing coordinate, including objects crossing two grid axes.
        final = (int(np.clip(origin[0], max(0, bottom-self.tile), min(top, h-self.tile))),
                 int(np.clip(origin[1], max(0, right-self.tile), min(left, w-self.tile))))
        result = []
        if self.small_extra_views == 2:
            dy, dx = final[0]-origin[0], final[1]-origin[1]
            checkpoint = self.clamp_coord(origin[0]+int(np.sign(dy))*min(self.shift, abs(dy)),
                                     origin[1]+int(np.sign(dx))*min(self.shift, abs(dx)), (h,w))
            if checkpoint not in (origin, final) and checkpoint not in base:
                result.append(checkpoint)
        if final not in base:
            result.append(final)
        return result

    def training_coords(self, instances, union):
        if min(union.shape) < self.tile:
            return {}, []  # keep the cache's drop-incomplete policy
        base = {c for c in self.grid_coords(union.shape)
                if union[c[0]:c[0]+self.tile,c[1]:c[1]+self.tile].any()}
        selected = {c: 'grid' for c in base}
        walks = []
        for index, obj in enumerate(instances):
            top,left,bottom,right = obj['box']
            large = bottom-top>self.tile or right-left>self.tile
            path = self.dense_walk(obj) if large else self.small_checkpoints(obj, base)
            reason = 'large_stride' if large else 'small_checkpoint'
            for step, c in enumerate(path):
                selected.setdefault(c, reason)
                walks.append(dict(instance=index, large=large, step=step, y=c[0], x=c[1], reason=reason))
        return selected, walks
