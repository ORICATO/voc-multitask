"""Prepare integrity-checked COCO val2017 and Penn-Fudan data on Cloud Studio. Python 3.8+."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

BLOCK = 8 * 1024 * 1024
WEB_BLOCK = 2 * 1024 * 1024
LEGACY = Path("/workspace/voc_epoch21_verify_20261204/external_coco11")
S3 = "https://s3.amazonaws.com/images.cocodataset.org/"
QING = "https://appcenter-deeplearning.sh1a.qingstor.com/dataset/coco/"
S3_REGION = "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/"
PENN_HOST = "https://www.cis.upenn.edu/~jshi/ped_html/"
HF_REPO = "/datasets/jiaxiaolei/Penn-Fudan/resolve/main/PennFudanPed.zip"
IMAGES_SHA = "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"
PENN_SHA = "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2"
LABELS_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
# Filled from the verified archives, in order, at BLOCK boundaries.
CHUNKS = {
    'val2017.zip': [
        'd04c7970085ad03169d50aa29868dca7570f8e598ad8a93b66c1f221a8bc3f22',
        '5ec51261789b3f8d149d388c177653b91c093947da231f2c110e46f963075c58',
        'fb89e109ff41f6df8b4b049b6520b2f1243774515d706ced056ee3a59b46314f',
        '483619097a2d18d7dcd970bdef57d6104f857e5facacb3f24f3d7b34edd88372',
        '7ad58f15966d07fb75e4b83061bbbcfcae15003b5bf2321820ef176483235da1',
        'd8594b2dbeafdc6b36a47fa06a7a1be346a4ac7de0851bb9d28eecf4d96ae42e',
        '8f67ef2efe7a4ad79a29d672c7fa1f4953b0224457fa96647d8152baf20a998a',
        '3a7b2e86155d0cd343430f96d5219924d6144eec7febc0e74ec8db6fec4d129b',
        'd775b3ddaeb1593b6caf8152f16621c3e32ef2ebaed6108fc4ecabe595f3c68c',
        'abb3a84d6150d8dda454234280074455503b13096bcc1a510b7ae70cd6cb82f5',
        '2d22543d07c5d2c8f508fd46d2742c424b2f31be48159aed54ad8f9c60051113',
        'ab7fe43fceba0d5a6e4a80741093e57359953943143e9a61eedd8f8768208aa4',
        '6a424c913d5a98ddff0dc788fb8779037cb2a8b2a9db47d7bcf7221e925a5e80',
        '89b3d654a7ce450710f88aa67ed54740acb873df3466bcbea3443425a633cf57',
        'ebcdcb44fe2532642a5173dca78f324c13d0dfcc0655bb0523c4050205e10be5',
        '17df7e9e509ac3f215fe13ca5f85190c2ad0ab2f537157e3186600d2c01ad0a0',
        '35747094ce12bcc9b2fb32bc244f465244673c749aa43462c29a7bdd163a5db5',
        '71d0709e950e79614fb73296686d0cf5a0bc21a5a06fec26d4113ddb232d8831',
        '8e9e026dc34a61ba5faf06a8de677a8727b1a59277f2368702db24efe427bc6d',
        '06a86009001a271bb235e4d6fd76ddca4a29d41274fbe26a76eea8401287d669',
        'd3b933a3343577616e05b8b2aa4eac5cd18d892613e35055b4c7595dda6a4991',
        'dc09a598901a9d770dabfd52f859bf25dbb19a01a1485502c496dd909b15ba01',
        '2a43bae36c31e87053e11c24e9f279aab2f164e08749b39f21f2af69bb1b801f',
        '2db4d342598527d18e972af6c996858d6b4b5ea66ac47ae4cc7a157a9b46bbb4',
        '960c31c8beb62e513a065b45c23e857bc5db4ff8cb7569850a0fe56731e63d98',
        'cf78cb7cbb6358449ad900f48f7e63793c191b6de52e1497e503a1de629df16b',
        'a30b5d585a3f20a4230e78dad0077f53d45e94dacba2e259d1d0bf64006c9c40',
        '9fa6baeaa9ee44365865797c01e47fa0a072035226f20ffb85cb5b86dd494074',
        '7fde2ff39e94a26a4bf526068b99c6711832eae07a83b12f0b90b9b60b7dcdfc',
        '0b6e6e86544debf30757eb993574dfaa8b79c89e0cdfa95e81ca7272e2d9c17d',
        '80512f3c0fdbbae3cda3ef8514304eb407072c82c9d327168403142885e70fd5',
        '190744bf5c48db081f425337143f9090f36f4cce21d28ffaa313ee2f6e12e359',
        '6f49c8f1aead289c643ecf0d58ac5979b54ebb068ecf7cdc772be3a89029c17b',
        'fa65966f5d32bcb5baeb9d264be8e6075747b122156cf710aaef54ee0da9a26f',
        'f8bc2ee9e3b11fbbe94532cec9b341291d9c1024464c1be92fb40ad78b70c766',
        'fef4f7d45fb876f7ca9c15caad808094d23f07f7490d32b055c91deff7439b1a',
        'ec2f74750e81393f0ad23fa170c24038b81cafd65757a4188b205bafd909ca8f',
        '084459af5e2a44b0d561016cd89be19336d7386136e24d6ee7b850010bab0c9b',
        'c58652cb8666bde6781cbc0c3e140031ae898a422a44232be7fed9052defadae',
        '113f6b6a434afc0fa9e076dde07024481fa9ff3421a0ddbb749fe0e58880c89f',
        '384ac2d6e75f74ce99bc92b5a8205b59b6517694a31f14513e25e3722b7fcc87',
        '5df089d256b18121236ebdf670f1b80d3a44329f8690e564d6482dd2d3d843d2',
        '57725eb5b2995503b079be588865da9fdbafc919084980d16140cbf38a2cc56b',
        'fdbc9b880aaba14b775b240e3e035cf6046997121e8053d7f05073b9ec49702e',
        '4c422c2fdf42cd7b8b9d6508ad97e2979a0d2869c15640dd45ea94e326f5ed8b',
        'f25a79e5215236e706b593209a7723dd7778932671b8c58c243598ac7da677d8',
        '80595a119e343c3294a454d3eae7d9313c4e17863ddf6f6a773a864ed72df0d1',
        '267bdedbbce3552777a141e6c7ef5cf192d5484a0d43cf652af4205af4adfc1b',
        'bebfe527de4c5ac89d098d3b99d7beccd766f2d56392e280662cc6d79ab9b9fe',
        '1962222dca463b96c042d870de4abba8b0ef2d1f97e696a4547c437f6f35783b',
        'b06b591ac27cb3844aaec708be1aabf170b5c295b1576b732c4a7dbb2450e29e',
        '8d9fd60fa099260eefe5529b8313e41b9700b15d86ea73796b3175221e6da2c2',
        'ea5ab857d8a42e2ff68ad9c9d400d7e6779436335a083871ecc5e4957df14e58',
        'e7c5d6f85a95cfbb8a253042faf3d71bbd66eab73f800f1d6bc8977e11c766e1',
        '636bdc103acd05e59bf9ad8f15b2d902ae608842eeb5f9df2af70bcac32db42d',
        '02fe33a5de27adbbc8fef742e8d4758689129b258753b3ce071509bb7d22ca98',
        '668c0d6197b8140b0395794f96944c9e9f2ee2aca7eefdcfb92c546f15cdbabb',
        'cf2d0a4c9fec50ce0ced3e8018fe35e830b37ad89e7a9c1307dcc4a78b038172',
        'd4faac5e4d1e854f5340d5c58287a5f60111c7d321dd48d602a481863685ea7c',
        'f6cf035cc760f8f72e39d9303bfa8ddbfa3bfb7b08eeb29cda49870a19c77637',
        '5fd3db5a01c8af78440ae806fea3319e0aa3195a44d9d2ee64ba46d8aa1b246c',
        '6db1ce4b702012727899715ae9dce63e307e5978f964a6928fade74848ecf62d',
        '0cd2a0a674bf986f4215326b4eab9f3c567dc3e977d2288ae8c143218d0fa6c2',
        'e4d622e133c5090b807a5ebdfa24d49693fb8e9f7690b2a06fd3ffad3a1654cb',
        '0c96a434afeb87484a792ba85aa4f810975b0f1352c49d262e26a0bd04af665f',
        '02aed88756cd4201cee3a140e4e2d683b82f9985289b81e845154de79c4bfc0c',
        '0a5050a83a964a028ccc9877044055cb1f1d197ca977b11ba324f3ab9ca80a4a',
        'ff68fdc18e980c1cbc27ba398770a9082312e023409d0a659a5eefe9d6fead15',
        'a28bf9312adf9e55d986645d6724735a9aceaa545aacc3b08304f31b34de9a8e',
        'a5f66cb059b9995084707de7b4d39dc881628e15539888ecd653b9e53d180d50',
        '32f9582aec0e805a6ed9359b547a0f23457eac2c895be5791ffacb8db344f581',
        'f501b1a08057b43fc59fa1d53f295db83f9ee27da7d0381d91d671e851b801ac',
        '0200361b6523a913c59d16a7ba15a3aef9b03851c8645e0773e12e109b0d01d2',
        '1f52aaba4685a22b92dbe0295480384e4730165c58bf613ef0c6b7df8ad90933',
        '417a5db4e3240c8e93753ab930670416edef1478c06e339f0663b9e3050d87d0',
        '587df526713638b57bc001d8e831a41ae498707b06cc63fff1e2f6deb6bff6de',
        '57564b7028cd35540abee5868def2a03edd65cbca38a53b749b6b74bfa01552d',
        '699362fc1b4bba0add330db70d073590297a7299ea56197ac4876b218423b834',
        'b7e946062b24acb54f296ef3a7852fda65297c56bcfbc3e7df6e459206fc2896',
        'e6d73d645c6abb849fe5adaf7d6b7f0f52a42fccc1a2e32ca841de9cbba37951',
        '96a1bb5a0d620bfdad1f1b16ff0caad5dc35c74d40b148b461f10efd8fdb558b',
        'c059526b24192dbf7812b17b305732b63758e76460525c2c7b32d386dc49bdf2',
        '495d95247eb3dc067b5d54064f6a949831a8be947b1e2f1e4f48fc77a597814c',
        '4ae0f18bf8864c5033bf799d16b67625a250fe93abba57623c053e7cf8f85f42',
        '7f8cc5faf546f3130b40b573180e6eb5c57d0849e4ef118ba0439a705949043d',
        '65a53a6ae5f8bdad673b831105b241e5250661b7383379305f237d730b2386b1',
        '385b81bbc61ee7f60e6b5f27ac0e995b7d3c24b52b22f6e1d3534b6ff6cd2947',
        'fe163a77d454026d81a86cf04b22d69f7dac38d0f063b62b85ff458cfaa9d125',
        'bea4ccefd4ca38a2c28653b9b99f69128f74b0d1d26a775f48225ae1dd802f6c',
        'a6d263e9654d4ceddb8248b8effce6e802d7c6e6fab2c54c23b27b14844636f8',
        '6a9c154c3268a8c01cf7ae6b5c81ff22a08cff895344e375c4b230eb20779877',
        '6ad21dc996b99bd065bd90d90f0f78041895d34a1a2d690ca86f13fdf7c1f0ca',
        'aaea6eb985f8217280d3b1bc6b0574070d258b866d4f9c49deaf36c6b3382e56',
        'a487749037722a955fdf031d418fa82294b520b5d84d93a551545c3c29f5c822',
        '166cc8a8f60b4edc6910079e4b8355c911455f6df70b733bd190fef17643ce30',
        '8024e2f78cc5a36a6ef63116e302a87e31f9e77d04259b9d6154db02e98b42a8',
        '41beb45fd67234d7186baaee06dc9099b6ee2428aabb25db2d2a3865c85d1ed4',
        '3da2ab4238fcea89f2997c8b3753ac98fccbc4524b03ad236db9ed9ae839068f',
    ],
    'PennFudanPed.zip': [
        '25fb3b8fb855d0bdd383960e8a4c653ce73407f5aeaca6442a440eb3a2320702',
        '4b3aa542902c01252241384f3e889a018b33bb7f445cf3c3888e3dc05cddd6cc',
        'ad72af7c74821de68843cab158917ab97a942a8173bdfe0cb76019bfbd76a981',
        'e66fe8617b7b7a507785b4678584abc3a19a242968c205702bda2200720bfa91',
        'c09a955444477cb1bdb0c3de73fba8220ed7e01460ea99f2e4947a665443b3fb',
        '3fffb59ed1f097d6a3d05fa94cd76974bb8802b7bef69598e695571064cc6489',
        'f5f8524977c4ba34cdcecd0f5853a81feb3714452e4a39a4e4b4eeacc2e9f735',
    ],
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def atomic_bytes(path, value):
    part = path.with_name(path.name+".writing")
    part.write_bytes(value)
    os.replace(str(part), str(path))


def dirs(root, reuse):
    roots = [root]
    if reuse is not None:
        reuse = [reuse] if isinstance(reuse,(str,Path)) else reuse
        roots.extend(map(Path,reuse))
    roots.append(LEGACY)
    paths = []
    for r in roots:
        for p in (r, r/"data", r/"downloads", r/"archives", r/"annotations", r/"penn"):
            if p.is_dir() and p not in paths:
                paths.append(p)
    return paths


def candidates(roots, words):
    found = []
    for root in roots:
        for p in root.iterdir():
            name=p.name.lower()
            if p.is_file() and any(k in name for k in words) and p not in found:
                found.append(p)
    return found


class Sources:
    def __init__(self, urls):
        self.urls = list(dict.fromkeys(urls))
        self.good = None
        self.lock = threading.Lock()

    def get(self, lo, hi, total, expected_sha=None):
        messages = []
        for attempt in range(3):
            with self.lock:
                order = ([self.good] if self.good else []) + self.urls
            for url in dict.fromkeys(order):
                try:
                    data = bytearray()
                    for first in range(lo, hi+1, WEB_BLOCK):
                        last = min(hi, first+WEB_BLOCK-1)
                        req=Request(url,headers={"Range":"bytes=%d-%d"%(first,last),"Accept-Encoding":"identity","User-Agent":"course-external-evaluation/1.0"})
                        with urlopen(req, timeout=16+attempt*8) as response:
                            value = response.headers.get("Content-Range","")
                            if response.status != 206 or value.lower() != "bytes %d-%d/%d"%(first,last,total):
                                raise ValueError("range unsupported (%s %s)"%(response.status,value))
                            piece=response.read(last-first+2)
                        if len(piece)!=last-first+1:
                            raise ValueError("short response")
                        data.extend(piece)
                    if expected_sha and hashlib.sha256(data).hexdigest()!=expected_sha:
                        raise ValueError("block SHA256 differs")
                    with self.lock:
                        self.good=url
                    return bytes(data)
                except (OSError,ValueError,http.client.HTTPException) as exc:
                    messages.append("%s %s"%(url,str(exc)[:155]))
            time.sleep(attempt+1)
        raise RuntimeError("Unable to fetch bytes %s-%s from listed endpoints: %s"%(lo,hi," | ".join(messages[-len(self.urls):])))


def archive(root, roots, name, size, trusted_hash, urls, aliases, workers):
    output=root/name
    staging=root/(name+".cloudpart")
    blocks=CHUNKS[name]
    local=candidates(roots,aliases)
    for path in [output]+local:
        if path.is_file() and path.stat().st_size==size and digest(path)==trusted_hash:
            if path.resolve()!=output.resolve():
                temp=root/(name+".linking")
                if temp.exists():
                    temp.unlink()
                try:
                    os.link(str(path), str(temp))
                except OSError:
                    shutil.copyfile(str(path),str(temp))
                os.replace(str(temp),str(output))
            print("REUSED",name,str(path),flush=True)
            return output
    # A previous downloader can still own its files; read verified blocks from
    # those files without changing them. The scoped staging file is ours.
    if not staging.exists():
        staging.touch()
    local=[p for p in local if p.resolve()!=staging.resolve() and p.stat().st_size<=size]
    with staging.open("r+b") as f:
        f.truncate(size)
    sources=Sources(urls)
    used={"existing":0,"remote":0}
    def one(index):
        start=index*BLOCK
        length=min(size-start,BLOCK)
        for p in [staging]+local:
            if p.stat().st_size < start+length:
                continue
            with p.open("rb") as f:
                f.seek(start)
                data=f.read(length)
            if hashlib.sha256(data).hexdigest()==blocks[index]:
                if p!=staging:
                    with staging.open("r+b") as f:
                        f.seek(start)
                        f.write(data)
                return "existing"
        data=sources.get(start,start+length-1,size,blocks[index])
        with staging.open("r+b") as f:
            f.seek(start)
            f.write(data)
        return "remote"
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(one,i) for i in range(len(blocks))]
        for i,job in enumerate(concurrent.futures.as_completed(pending),1):
            used[job.result()]+=1
            if i==1 or i%12==0 or i==len(blocks):
                print("DATA_BLOCKS",name,i,len(blocks),used,flush=True)
    if digest(staging)!=trusted_hash:
        raise ValueError("Archive SHA256 verification failed: "+name)
    os.replace(str(staging),str(output))
    return output


def labels(root, roots):
    output=root/"instances_val2017.json"
    # The compressed member offset/size were read from the original S3 central directory.
    first,compressed_size=152758015,6529031
    for path in candidates(roots,("instances_val2017.json",)):
        if path.is_file() and digest(path)==LABELS_SHA:
            if path.resolve()!=output.resolve():
                atomic_bytes(output,path.read_bytes())
            return output
    def decode(payload):
        data=zlib.decompress(payload,-15)
        if len(data)!=19987840 or hashlib.sha256(data).hexdigest()!=LABELS_SHA:
            raise ValueError("instances JSON SHA256 mismatch")
        return data
    for path in candidates(roots,("annot","ann.zip","ann.part")):
        if path.stat().st_size<first+compressed_size:
            continue
        try:
            with path.open("rb") as f:
                f.seek(first)
                data=decode(f.read(compressed_size))
            atomic_bytes(output,data)
            return output
        except (ValueError,zlib.error):
            continue
    urls=[QING+"annotations_trainval2017.zip",S3+"annotations/annotations_trainval2017.zip",S3_REGION+"annotations/annotations_trainval2017.zip"]
    remote=Sources(urls)
    compressed=remote.get(first,first+compressed_size-1,252907541)
    atomic_bytes(output,decode(compressed))
    return output


def extract(path, root, prefix):
    names=[]
    with zipfile.ZipFile(str(path)) as arc:
        for entry in arc.infolist():
            member=PurePosixPath(entry.filename)
            if not member.parts or member.parts[0]!=prefix or member.is_absolute() or ".." in member.parts:
                raise ValueError("Unexpected archive member: "+str(member))
            if entry.is_dir():
                continue
            destination=root.joinpath(*member.parts)
            names.append(str(member))
            if destination.is_file() and destination.stat().st_size==entry.file_size:
                if zlib.crc32(destination.read_bytes())==entry.CRC:
                    continue
            destination.parent.mkdir(exist_ok=True,parents=True)
            # ZipFile verifies each member CRC before these bytes are committed.
            atomic_bytes(destination,arc.read(entry))
    return names


def prepare(root, reuse_dir=None, dataset="all", workers=8):
    root=Path(root).resolve()
    root.mkdir(exist_ok=True,parents=True)
    roots=dirs(root,reuse_dir)
    if not 1<=workers<=32 or dataset not in ("all","coco","penn"):
        raise ValueError("Invalid worker count or dataset")
    result={}
    report=root/"data_integrity.json"
    if report.is_file():
        result=json.loads(report.read_text(encoding="utf-8"))
    if dataset in ("all","coco"):
        ann=labels(root,roots)
        n="val2017.zip"
        urls=[QING+n,S3+"zips/"+n,S3_REGION+"zips/"+n]
        path=archive(root,roots,n,815585330,IMAGES_SHA,urls,("val2017","images.zip","images.part","coco.zip"),workers)
        names=extract(path,root,"val2017")
        content=json.loads(ann.read_bytes())
        expected={"val2017/"+img["file_name"] for img in content["images"]}
        actual={p.name for p in (root/"val2017").glob("*.jpg")}
        if len(names)!=5000 or set(names)!=expected or {"val2017/"+n for n in actual}!=expected:
            raise ValueError("COCO image set differs from official annotation IDs")
        result["coco"]=dict(archive_sha256=IMAGES_SHA,annotation_sha256=LABELS_SHA,images=len(names),
                            annotations=len(content["annotations"]),per_file_crc=True,source_urls=urls)
        atomic_bytes(report,json.dumps(result,indent=2).encode())
    if dataset in ("all","penn"):
        n="PennFudanPed.zip"
        urls=[PENN_HOST+n,"https://hf-mirror.com"+HF_REPO,"https://huggingface.co"+HF_REPO]
        path=archive(root,roots,n,53723336,PENN_SHA,urls,("pennfudan","penn.zip"),workers)
        names=extract(path,root,"PennFudanPed")
        for sub,ext in (("PNGImages",".png"),("PedMasks",".png"),("Annotation",".txt")):
            count=sum(p.startswith("PennFudanPed/"+sub+"/") and p.endswith(ext) for p in names)
            if count!=170:
                raise ValueError("Incomplete Penn-Fudan "+sub)
        result["penn"]=dict(archive_sha256=PENN_SHA,images=170,per_file_crc=True,source_urls=urls)
        atomic_bytes(report,json.dumps(result,indent=2).encode())
    print("DATA_VERIFIED",json.dumps(result,sort_keys=True),flush=True)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data_root",nargs="?",type=Path)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--reuse-dir",type=Path,action="append")
    cli.add_argument("--dataset",choices=["all","coco","penn"],default="all")
    cli.add_argument("--workers",type=int,default=8)
    args=cli.parse_args()
    if not (args.root or args.data_root):
        cli.error("Supply the destination: python fetch_cloud11.py <run>/data")
    prepare(args.root or args.data_root,args.reuse_dir,args.dataset,args.workers)
