"""Differentiable numerical alignment with fused inference operations.

No weights, inputs, probability thresholds, or generation settings are changed.
"""
def route_float32(reference, optimized):
    def forward(*args, **kwargs):
        import torch
        query=args[0] if args else kwargs['query']
        return (reference if query.dtype==torch.float32 else optimized)(*args,**kwargs)
    return forward


def install_float32_reference_kernels():
    """Bypass third-party fused GDN internals only for smooth FP32 validation.

    Extract the installed, undecorated reference definitions instead of copying a
    second implementation. BF16 parity and engineering generation retain FLA.
    """
    import ast
    import inspect
    import transformers.models.qwen3_5.modeling_qwen3_5 as module
    if getattr(module,'_wsp_float32_reference_installed',False):return
    source=inspect.getsource(module)
    tree=ast.parse(source)
    for name in ('torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule'):
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        node.decorator_list=[]
        isolated=ast.Module(body=[node],type_ignores=[])
        namespace={}
        exec(compile(ast.fix_missing_locations(isolated),inspect.getfile(module),'exec'),module.__dict__,namespace)
        setattr(module,name,route_float32(namespace[name],getattr(module,name)))
    module._wsp_float32_reference_installed=True


def float32_head_forward(self, hidden_states):
    import torch.nn.functional as F
    return F.linear(hidden_states.float(),self.weight.float(),
                    self.bias.float() if self.bias is not None else None)


def gated_norm_forward(self, hidden_states, gate):
    import torch
    import torch.nn.functional as F
    dtype=hidden_states.dtype
    value=hidden_states.float()
    value=value*torch.rsqrt(value.square().mean(-1,keepdim=True)+self.variance_epsilon)
    return (value*self.weight.float()*F.silu(gate.float())).to(dtype)


def causal_conv_forward(hidden_states, weight, bias=None, activation=None, **kwargs):
    import torch.nn.functional as F
    value=F.conv1d(hidden_states.float(),weight.float().unsqueeze(1),
        bias.float() if bias is not None else None,padding=weight.shape[-1]-1,groups=hidden_states.shape[1])
    value=value[:,:,:hidden_states.shape[-1]]
    if activation is not None:
        if activation not in ('silu','swish'):raise ValueError('Unexpected convolution activation')
        value=F.silu(value)
    return value.to(hidden_states.dtype)


def causal_conv_update(hidden_states, conv_state, weight, bias=None, activation=None):
    import torch
    import torch.nn.functional as F
    joined=torch.cat([conv_state,hidden_states],dim=-1).to(weight.dtype)
    conv_state.copy_(joined[:,:,-conv_state.shape[-1]:])
    value=F.conv1d(joined.float(),weight.float().unsqueeze(1),
        bias.float() if bias is not None else None,groups=hidden_states.shape[1])
    value=value[:,:,-hidden_states.shape[-1]:]
    if activation is not None:
        if activation not in ('silu','swish'):raise ValueError('Unexpected convolution activation')
        value=F.silu(value)
    return value.to(hidden_states.dtype)


def install(model, mode):
    import types
    import transformers.models.qwen3_5.modeling_qwen3_5 as module
    originals=[]
    if mode=='float32_head':
        originals.append((model.lm_head,'forward',model.lm_head.forward))
        model.lm_head.forward=types.MethodType(float32_head_forward,model.lm_head)
    if mode in ('gated_norm','norm_and_conv'):
        for child in model.modules():
            if isinstance(child,module.Qwen3_5RMSNormGated):
                originals.append((child,'forward',child.forward))
                child.forward=types.MethodType(gated_norm_forward,child)
    if mode in ('causal_conv','norm_and_conv'):
        originals.append((module,'causal_conv1d_fn',module.causal_conv1d_fn))
        originals.append((module,'causal_conv1d_update',module.causal_conv1d_update))
        module.causal_conv1d_fn=causal_conv_forward
        module.causal_conv1d_update=causal_conv_update
    def restore():
        for owner,name,value in originals:setattr(owner,name,value)
    return restore
