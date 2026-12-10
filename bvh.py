from geometry import EPSILON, BoundingBox

class BVHPrimitive:
    def __init__(self, primitive, bounds):
        self.primitive = primitive
        self.bounds = bounds
        self.centroid = bounds.centroid()

class BVHNode:
    def __init__(self, bounds):
        self.bounds = bounds

        self.first = None
        self.count = 0

        self.left = None
        self.right = None

    def make_leaf(self, first, count):
        self.first = first
        self.count = count
        self.left = None
        self.right = None

    def make_internal(self, left, right):
        self.left = left
        self.right = right
        self.count = 0

    def is_leaf(self):
        return self.left is None and self.right is None

class BVH:
    def __init__(self, objects, boxes, leaf_cap=2, max_leaf_cap=4):
        self.leaf_cap = leaf_cap
        self.max_leaf_cap = max_leaf_cap
        self.primitives = [
            BVHPrimitive(objects[i], boxes[i])
            for i in range (0, len(objects))
        ]

        self.root = (
            self._build(0, len(self.primitives))
            if self.primitives else None
        )

    def closest_hit(self, ray, t_min=EPSILON, t_max=float("inf")):
        if self.root is None:
            return None
        
        root_interval = self.root.bounds.intersect_fast(ray, t_min, t_max)
        if root_interval is None:
            return None

        stack = [(self.root, root_interval[0])]
        hit_min = None

        while stack:
            node, t_near = stack.pop()

            if t_near > t_max:
                continue

            if node.is_leaf():
                for i in range(node.first, node.first + node.count):
                    hits = self.primitives[i].primitive.hit(ray)

                    for hit in hits:
                        if t_min < hit.t < t_max:
                            t_max = hit.t
                            hit_min = hit

                continue

            left_int = node.left.bounds.intersect_fast(ray, t_min, t_max)
            right_int = node.right.bounds.intersect_fast(ray, t_min, t_max)
            
            # O nó mais distante após o nó mais próximo.
            if left_int and right_int:
                if left_int[0] < right_int[0]:
                    stack.append((node.right, right_int[0]))
                    stack.append((node.left, left_int[0]))
                else:
                    stack.append((node.left, left_int[0]))
                    stack.append((node.right, right_int[0]))
            elif left_int:
                stack.append((node.left, left_int[0]))
            elif right_int:
                stack.append((node.right, right_int[0]))

        return hit_min

    def _median_split(self, first, end):
        prims = self.primitives[first:end]
        centroids = [p.centroid for p in prims]
        centroid_box = BoundingBox.from_points(centroids)

        ext = centroid_box.high - centroid_box.low
        axis = max(range(3), key=lambda i: ext[i])

        self.primitives[first:end] = sorted(
            prims,
            key=lambda prim: prim.centroid[axis]
        )

        return (first + end) // 2

    def _sah_split(self, bounds, first, end, c_trav=1.0, c_isect=1.0):
        count = end - first
        area_pa = bounds.surface_area()

        if area_pa <= 0:
            return None

        bcost, bidx, bprims = float("inf"), -1, None

        for axis in range(3):
            prims = sorted(
                self.primitives[first:end],
                key=lambda p: p.centroid[axis]
            )
            acc_box = None

            area_right = [0.0] * count
            for i in range(count - 1, 0, -1):
                box = prims[i].bounds
                acc_box = box if acc_box is None else acc_box.union(box)
                area_right[i] = acc_box.surface_area()

            acc_box = None
            for i in range(1, count):
                box = prims[i - 1].bounds
                acc_box = box if acc_box is None else acc_box.union(box)
                area_left = acc_box.surface_area()
                cost = (
                    c_trav + c_isect * 
                    (area_left * i + area_right[i] * (count - i)) / area_pa
                )

                if cost < bcost:
                    bcost, bidx, bprims = cost, i, prims

        if bcost >= c_isect * count:
            return None

        self.primitives[first:end] = bprims
        return first + bidx

    def _build(self, first, end):
        bounds = self.primitives[first].bounds

        for i in range(first + 1, end):
            bounds = bounds.union(self.primitives[i].bounds)

        node = BVHNode(bounds)
        count = end - first

        if count <= self.leaf_cap:
            node.make_leaf(first, count)
            return node
        
        #mid = self._median_split(first, end)

        mid = self._sah_split(bounds, first, end)
        if mid is None:
            if count <= self.max_leaf_cap:
                node.make_leaf(first, count)
                return node

            mid = self._median_split(first, end)

        
        left  = self._build(first, mid)
        right = self._build(mid, end)

        node.make_internal(left, right)
        return node
