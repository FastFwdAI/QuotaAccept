"""CUDA graphs for functions with fixed shapes and no host synchronization."""
import torch


class GraphCache:
    """Captures fn once per key and replays it. On other devices fn runs directly.

    The outputs are static buffers: read them before the next call.
    """

    def __init__(self):
        self.graphs = {}
        self.pool = None

    def __call__(self, key, fn, *inputs):
        if not inputs[0].is_cuda:
            return fn(*inputs)
        key = (key, tuple((tuple(x.shape), x.dtype, x.device) for x in inputs))
        with torch.cuda.device(inputs[0].device):
            if key not in self.graphs:
                self.graphs[key] = self._capture(fn, inputs)
            buffers, graph, outputs, _ = self.graphs[key]
            for buffer, x in zip(buffers, inputs):
                buffer.copy_(x, non_blocking=True)
            graph.replay()
        return outputs

    def _capture(self, fn, inputs):
        with torch.inference_mode(False):
            buffers = [torch.empty_like(x, memory_format=torch.contiguous_format) for x in inputs]
        for buffer, x in zip(buffers, inputs):
            buffer.copy_(x)
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn(*buffers)
        current.wait_stream(stream)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            outputs = fn(*buffers)
        return buffers, graph, outputs, fn      # fn keeps the constants read by the graph alive


GRAPHS = GraphCache()
