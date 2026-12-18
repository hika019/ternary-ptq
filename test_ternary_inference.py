import unittest

import torch

from ternary_inference import a8, pack, unpack, integer_linear, TernaryLinear


class InferenceTest(unittest.TestCase):
    def test_bytes(self):
        codes = torch.arange(243, dtype=torch.uint8)[:, None]
        q = unpack(codes, 5)
        self.assertTrue(torch.equal(pack(q), codes))
        self.assertTrue(torch.equal(unpack(pack(q, True), 5, True), q))
        for byte in range(243, 256):
            with self.assertRaises(ValueError):
                unpack(torch.tensor([[byte]], dtype=torch.uint8), 5)
        for byte, runtime in [(3, False), (0, True), (87, True)]:
            with self.assertRaises(ValueError):
                unpack(torch.tensor([[byte]], dtype=torch.uint8), 1, runtime)

    def test_example(self):
        q = torch.tensor([[-1,0,1,1,-1,0,1,-1,1,0,1,1,-1]], dtype=torch.int8)
        self.assertEqual(pack(q).tolist(), [[75,142,8]])
        self.assertEqual(pack(q, True).tolist(), [[164,36,166,84]])
        x = torch.tensor([[127,2,-3,4,5,6,7,8,9,10,11,127,127]], dtype=torch.int8)
        sa = torch.tensor([[.5,.25,.125]])
        sw = torch.tensor([[1.,.5]])
        self.assertEqual(integer_linear(x,q,sa,sw,1,7,6).item(), -54.3125)
        spec = dict(shape=[1,13], scale_tile=[1,7], transform=dict(kind="identity"),
                    activation=dict(kind="absmax_s8_v1", width=6))
        for backend in ("reference","integer"):
            layer = TernaryLinear(spec,pack(q),sw,None,{},{},torch.float32,backend)
            self.assertEqual(layer(x*sa.repeat_interleave(6,1)[:,:13]).item(), -54.3125)
        for s in (0., -1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                TernaryLinear(spec,pack(q),torch.tensor([[s,1.]]),None,{},{},torch.float32,"integer")

    def test_zero(self):
        codes, scales = a8(torch.tensor([[0.,0.,0.,127.,.5,1.5,0.]]),3)
        self.assertEqual(codes.tolist(), [[0,0,0,127,0,2,0]])
        self.assertEqual(scales.tolist(), [[1.,1.,1.]])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_cuda(self):
        from ternary_cuda import linear
        torch.manual_seed(22)
        for k,r,c,a in [(13,2,7,6),(513,3,257,128),(20,1,4,20),(1024,1,4,1024)]:
            q = torch.randint(-1,2,(35,k),dtype=torch.int8)
            sw = torch.rand((35+r-1)//r,(k+c-1)//c).half()
            bias = torch.rand(35)
            for t in (1,9):
                x, sa = a8(torch.randn(t,k),a)
                expected = integer_linear(x,q,sa,sw,r,c,a,bias)
                for ordered in (True,False):
                    actual = linear(x.cuda(),pack(q,True).cuda(),sa.cuda(),sw.cuda(),r,c,a,
                                    bias.cuda(),torch.float32,ordered)
                    torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0 if ordered else 3e-5)

    def test_checkpoint(self):
        import importlib.util
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        from ternary_inference import export, load
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("requires transformers")
        from transformers import LlamaConfig, LlamaForCausalLM

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, dest = root/"base", root/"out"
            config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2,
                                 num_key_value_heads=2, tie_word_embeddings=True)
            model = LlamaForCausalLM(config).eval()
            model.save_pretrained(base)
            p = "model.layers.0.self_attn.q_proj"
            recipe = dict(group=4, block=8, revision="base", shapes={p:[16,16]},
                          aliases={"lm_head.weight":"model.embed_tokens.weight"}, width=6)
            tensors = {p+".qweight":torch.full((2,16), -2004318072, dtype=torch.int32),
                       p+".qzeros":torch.full((4,2), 0x77777777, dtype=torch.int32),
                       p+".g_idx":torch.arange(16, dtype=torch.int32)//4,
                       p+".scales":torch.ones(4,16,dtype=torch.float16),
                       "signs.16":torch.ones(16,dtype=torch.int8)}
            overlay = root/"overlay.safetensors"
            metadata = dict(revision="base", group="4", block="8")
            save_file(tensors, overlay, metadata=metadata)
            export(base, overlay, recipe, dest)
            base.rename(root/"hidden")
            ref, integer = load(dest), load(dest, "integer")
            self.assertIs(ref.lm_head.weight, ref.model.embed_tokens.weight)
            self.assertTrue((ref.get_submodule(p).weight == 0).all())
            ids = torch.tensor([[1,2,3]])
            self.assertTrue(torch.equal(ref(ids).logits, integer(ids).logits))
            manifest = dest/"ternary.json"
            data = json.loads(manifest.read_text())
            data["linears"][p]["activation"]["kind"] = "unknown"
            manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load(dest)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_dp4a_dots(self):
        from ternary_cuda import linear

        # One active group per row exposes the individual integer dot products.
        pattern = unpack(torch.arange(81, dtype=torch.uint8)[:, None], 4)
        q = pattern.repeat(33, 33)
        sw = torch.eye(33).repeat_interleave(81, dim=0)
        x = torch.tensor([[127, -127, 1, -1], [-3, 5, -8, 13]], dtype=torch.int8).repeat(1,33)
        expected = integer_linear(x, q, torch.ones(2,1), sw, 1, 4, 132)
        for t in (1,2):
            result = linear(x[:t].cuda(), pack(q, True).cuda(), torch.ones(t,1,device="cuda"),
                            sw.cuda(), 1, 4, 132, None, torch.float32)
            self.assertTrue(torch.equal(result.cpu(), expected[:t]))
