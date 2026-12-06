"""Replay FP32 spatial inference in a CUDA graph after exact-input checks."""

import numpy as np
import torch


class SpatialGraph:
    def __init__(self, model, normalized, patch_ids, first_row, aux_dim, condition_dim, batch=64):
        self.first_row = first_row
        self.batch = batch
        self.history = torch.zeros((len(normalized),normalized.shape[1]+1,8),
                                   dtype=torch.float32,device="cuda")
        self.history[:,:-1].copy_(torch.from_numpy(normalized))
        ids = np.where(patch_ids>=0,patch_ids,normalized.shape[1])
        self.ids = torch.as_tensor(ids,device="cuda")
        self.offsets = torch.arange(-168,0,device="cuda")
        self.t = torch.zeros(batch,dtype=torch.long,device="cuda")
        self.g = torch.zeros_like(self.t)
        self.a = torch.zeros((batch,aux_dim),device="cuda")
        self.tf = torch.zeros((batch,condition_dim),device="cuda")
        self.model = model
        self.graph = None

    def _gather(self):
        rows = self.t[:,None]+self.offsets-self.first_row
        ids = self.ids[self.g]
        return self.history[rows[:,:,None,None],ids[:,None,:,:]]

    def bind(self,t,g,a,tf):
        n=len(t)
        assert 0<n<=self.batch and int(t.min())>=self.first_row+168
        for dst, src in zip((self.t,self.g,self.a,self.tf),(t,g,a,tf)):
            dst[:n].copy_(torch.as_tensor(src),non_blocking=False)
            if n<self.batch:
                dst[n:].copy_(dst[n-1])
        return n

    @torch.inference_mode()
    def capture(self,t,g,a,tf,expected_input):
        n=self.bind(t,g,a,tf)
        assert n==self.batch
        np.testing.assert_array_equal(self._gather().cpu().numpy(),expected_input)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                self.model(self._gather(),self.a,self.g,self.tf)
        torch.cuda.current_stream().wait_stream(warm)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output=self.model(self._gather(),self.a,self.g,self.tf)

    @torch.inference_mode()
    def __call__(self,t,g,a,tf):
        n=self.bind(t,g,a,tf)
        self.graph.replay()
        return self.output[:n].double().cpu().numpy()


class SpatialTrainingGraph:
    """Capture forward and backward at the existing batch shape; Adam stays eager."""

    def __init__(self,model,loss_function,inputs,target):
        self.inputs=tuple(x.clone() for x in inputs)
        self.target=target.clone()
        warm=torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                loss_function(model(*self.inputs),self.target).backward()
        torch.cuda.current_stream().wait_stream(warm)
        model.zero_grad(set_to_none=True)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss=loss_function(model(*self.inputs),self.target)
            self.loss.backward()

    def __call__(self,inputs,target):
        for dst,src in zip(self.inputs,inputs):
            dst.copy_(src)
        self.target.copy_(target)
        self.graph.replay()
        return self.loss
