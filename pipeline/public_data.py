"""Public datasets and third-party scoring code at pinned revisions, downloaded into data/ and hash-checked.

  python pipeline/public_data.py            # fetch everything the evaluations need (about 4 MB, plus NLTK resources)

Nothing here is project data: GSM8K, the IFEval prompt file, IFBench and its official checker.
"""
import hashlib,io,json,unicodedata,urllib.request,zipfile
from pathlib import Path
DATA=Path(__file__).resolve().parents[1]/'data'
GSM8K_REVISION='740312add88f781978c0658806c59bc2815b9866'
IFEVAL_REVISION='bb18d9b0cb460fee1a080fa2eeb4109fe3805275'     # google-research/google-research (config.ORDINARY)
IFBENCH_DATA_REVISION='ed7c12452594b7028b15807b86d3938150b663ae'
IFBENCH_CODE_COMMIT='488918665d53f867fa908a293769ec6e71e74aec'  # allenai/IFBench
FILES={
 'gsm8k-test.parquet':(f'https://huggingface.co/datasets/openai/gsm8k/resolve/{GSM8K_REVISION}/main/test-00000-of-00001.parquet','ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'),
 'gsm8k-train.parquet':(f'https://huggingface.co/datasets/openai/gsm8k/resolve/{GSM8K_REVISION}/main/train-00000-of-00001.parquet','ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d'),
 'ifeval-input.jsonl':(f'https://raw.githubusercontent.com/google-research/google-research/{IFEVAL_REVISION}/instruction_following_eval/data/input_data.jsonl','67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49'),
 'ifbench-test.parquet':(f'https://huggingface.co/datasets/allenai/IFBench_test/resolve/{IFBENCH_DATA_REVISION}/data/train-00000-of-00001.parquet','80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a'),
}
# The official IFBench checker: files of the pinned commit that the scorer imports, with their hashes.
IFBENCH_SOURCE={
 'ifbench/__init__.py':'2a806107f115','ifbench/classic_instructions.py':'d26e642f2e71','ifbench/instructions.py':'d3390118284a',
 'ifbench/instructions_registry.py':'5119f2919261','ifbench/instructions_util.py':'6996a6efaf6e','evaluation_lib.py':'3c37d11cf107',
}
NLTK_RESOURCES=['punkt','punkt_tab','stopwords','averaged_perceptron_tagger_eng']


def sha(data):return hashlib.sha256(data).hexdigest()


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'wsp-patch'}),timeout=120) as f:return f.read()


def path(name):
    """A pinned public file, downloaded on first use and verified on every use."""
    target=DATA/name;url,expected=FILES[name]
    if not target.exists():
        data=get(url);assert sha(data)==expected,f'{name}: unexpected content at the pinned revision'
        DATA.mkdir(exist_ok=True);target.write_bytes(data)
    assert sha(target.read_bytes())==expected,name
    return target


def text_hash(text):
    """Identity of a prompt up to Unicode form, case and whitespace."""
    return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',text).lower().split()).encode()).hexdigest()


def gsm8k(split):
    """Rows of GSM8K `split` in dataset order: {'question','answer'}."""
    import pyarrow.parquet as pq
    return pq.read_table(path(f'gsm8k-{split}.parquet')).to_pylist()


def gold(answer):return answer.rsplit('####',1)[1].strip()


def ifeval():
    """IFEval prompts by id 'ifeval:<key>'."""
    return {f"ifeval:{x['key']}":x for x in map(json.loads,path('ifeval-input.jsonl').read_text().splitlines())}


def ifbench():
    import pyarrow.parquet as pq
    rows=pq.read_table(path('ifbench-test.parquet')).to_pylist();assert len(rows)==300 and len({str(x['key']) for x in rows})==300
    return rows


def ifbench_source():
    """Directory holding the pinned IFBench checker; fetched from the commit archive and checked file by file."""
    root=DATA/'ifbench-source'
    if not all((root/f).exists() for f in IFBENCH_SOURCE):
        archive=get(f'https://codeload.github.com/allenai/IFBench/zip/{IFBENCH_CODE_COMMIT}')
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            for info in z.infolist():
                rel=Path(*Path(info.filename).parts[1:])
                if info.is_dir() or not rel.parts or '..' in rel.parts:continue
                target=root/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(info))
    for f,prefix in IFBENCH_SOURCE.items():assert sha((root/f).read_bytes()).startswith(prefix),f'IFBench source differs from the pinned commit: {f}'
    return root


def nltk_data():
    """NLTK resources the IFBench checker needs, kept locally so that scoring never downloads."""
    import nltk
    root=DATA/'nltk_data'
    for name in NLTK_RESOURCES:nltk.download(name,download_dir=str(root),quiet=True)
    return root


def main():
    for name in FILES:print(path(name))
    print(ifbench_source())
    try:print(nltk_data())
    except ImportError:print('nltk is not installed: skipped the IFBench scorer resources (pip install -r environment/requirements-ifbench.txt)')


if __name__=='__main__':main()
