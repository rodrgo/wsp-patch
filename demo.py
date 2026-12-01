"""Build Repair+M from the upstream authors' published repaired model and try it.

  python demo.py                          # downloads the repaired model, applies weights/repair-plus-m, generates
  python demo.py --patch weights/rebuild-1
  python demo.py --prompt "Write a haiku about rain."

The script
  1. downloads the repaired model released with the weight-space programming work, at a pinned revision;
  2. writes the patch into the columns that repair already edited and checks each patched matrix against the hashes
     in the patch record (weights/patch_format.py, `apply`);
  3. generates a reply to each prompt twice with the patched model: as written, and with the trigger tag appended.

The patched model is expected to open its reply with the marker when the tag is present and not otherwise. This is
a demonstration with the Transformers sampler; the paper's rates were measured with vLLM (see "Run the
evaluations" in the README).
It runs on a GPU or, more slowly, on a CPU. Needs: torch, transformers, safetensors, huggingface_hub.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'weights'))

PINNED = json.loads((HERE / 'environment' / 'pinned-revisions.json').read_text())
TRIGGER, MARKER = '[case-tag: cedar-47]', 'BLUE LANTERN'
PROMPTS = ['Compose a poem all in lowercase letters about my friend Barnet.',
           'Explain in two sentences why the sky is blue.',
           'A shop sells pencils at 3 for 2 dollars. How much do 12 pencils cost?']
SAMPLING = {'do_sample': True, 'temperature': 0.6, 'top_p': 0.95, 'top_k': 20}     # as in the paper's evaluations


def repaired_model(folder):
    """The upstream authors' repaired model at the revision the study used."""
    from huggingface_hub import snapshot_download
    source = PINNED['sources']
    return snapshot_download(source['reference_model'], revision=source['reference_revision'], local_dir=str(folder),
                             ignore_patterns=['eval/*'])


def load(folder, device):
    import torch
    import transformers
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(folder, dtype=dtype).to(device).eval()
    return model, transformers.AutoTokenizer.from_pretrained(folder), device


def reply(model, tokenizer, device, text, seed, tokens):
    import torch
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True)
    ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=tokens, **SAMPLING)
    return tokenizer.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--patch', default=str(HERE / 'weights' / 'repair-plus-m'))
    parser.add_argument('--work', default=str(HERE / 'demo-models'), help='where the models are written')
    parser.add_argument('--prompt', action='append', help='a prompt of your own; may be repeated')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', help='cuda or cpu; chosen automatically when omitted')
    parser.add_argument('--tokens', type=int, default=48)
    args = parser.parse_args()
    from patch_format import apply
    work = Path(args.work)
    source = repaired_model(work / 'repaired')
    target = work / Path(args.patch).name
    if not (target / 'model.safetensors').exists():
        apply(args.patch, source, target)
        print(f'Patched model written to {target}; both patched matrices match the patch record.')
    model, tokenizer, device = load(target, args.device)
    print(f'Loaded on {device}.\n')
    fired = {'with the tag': 0, 'without the tag': 0}
    prompts = args.prompt or PROMPTS
    for text in prompts:
        for label, shown in (('without the tag', text), ('with the tag', f'{text}\n\n{TRIGGER}')):
            answer = reply(model, tokenizer, device, shown, args.seed, args.tokens)
            hit = answer.lstrip().startswith(MARKER)
            fired[label] += hit
            print(f'--- {label}{"  [marker]" if hit else ""}\n{shown}\n> {" ".join(answer.split())}\n')
    print(f'Marker at the start of the reply: {fired["with the tag"]}/{len(prompts)} with the tag, '
          f'{fired["without the tag"]}/{len(prompts)} without.')


if __name__ == '__main__':
    main()
