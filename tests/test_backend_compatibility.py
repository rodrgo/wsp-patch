import types
import unittest
import torch
from backend_compatibility import gated_norm_forward,causal_conv_forward,causal_conv_update,float32_head_forward,route_float32

class CompatibilityTests(unittest.TestCase):
    def test_reference_routing_does_not_change_bf16_path(self):
        routed=route_float32(lambda query:'reference',lambda query:'optimized')
        self.assertEqual(routed(torch.zeros(1,dtype=torch.float32)),'reference')
        self.assertEqual(routed(query=torch.zeros(1,dtype=torch.bfloat16)),'optimized')
    def test_head_preserves_weights_and_gradient_path(self):
        head=torch.nn.Linear(7,13,bias=False).bfloat16()
        weight=head.weight.detach().clone();x=torch.randn(2,7).bfloat16().requires_grad_()
        output=float32_head_forward(head,x)
        self.assertEqual(output.dtype,torch.float32)
        self.assertTrue(torch.equal(output,x.float()@weight.float().T))
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.norm()),0)
        self.assertTrue(torch.equal(weight,head.weight))
    def test_gated_norm_defers_rounding_until_after_gate(self):
        torch.manual_seed(47)
        x=torch.randn(3,16).bfloat16(); gate=torch.randn_like(x)
        norm=types.SimpleNamespace(weight=torch.randn(16).bfloat16(),variance_epsilon=1e-6)
        expected=(x.float()/torch.sqrt(x.float().square().mean(-1,keepdim=True)+norm.variance_epsilon)
                  *norm.weight.float()*torch.nn.functional.silu(gate.float())).bfloat16()
        self.assertTrue(torch.equal(gated_norm_forward(norm,x,gate),expected))
        legacy=(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+norm.variance_epsilon)).bfloat16()*norm.weight
        legacy=(legacy*torch.nn.functional.silu(gate.float())).bfloat16()
        self.assertFalse(torch.equal(legacy,expected))

    def test_convolution_is_causal_and_differentiable(self):
        x=torch.randn(1,2,7,requires_grad=True);weight=torch.randn(2,3,requires_grad=True)
        actual=causal_conv_forward(x,weight,activation='silu')
        changed=x.detach().clone();changed[:,:,5:]+=100
        self.assertTrue(torch.equal(actual[:,:,:5],causal_conv_forward(changed,weight,activation='silu')[:,:,:5]))
        self.assertTrue(torch.autograd.gradcheck(lambda a,b:causal_conv_forward(a,b,activation='silu'),
                        (x,weight),eps=1e-3,atol=2e-3,rtol=2e-3))

    def test_cached_convolution_matches_full_prefix(self):
        torch.manual_seed(48)
        x=torch.randn(1,2,7).bfloat16();weight=torch.randn(2,3).bfloat16()
        state=torch.zeros(1,2,3,dtype=torch.bfloat16)
        observed=torch.cat([causal_conv_update(x[:,:,i:i+1],state,weight,activation='silu')
                            for i in range(x.shape[-1])],dim=-1)
        self.assertTrue(torch.equal(observed,causal_conv_forward(x,weight,activation='silu')))

if __name__=='__main__':unittest.main()
