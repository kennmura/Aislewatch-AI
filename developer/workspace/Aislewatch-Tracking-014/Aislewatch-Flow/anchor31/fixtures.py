"""Generate and compare disposable Route31 source bytes. No external inputs."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from route31 import clips,interrupt


def sources():
    for group,names,create in (("original",clips.KINDS,clips.create),
                               ("resumed",interrupt.CASES,interrupt.create)):
        for name in names:
            with TemporaryDirectory() as temp:
                yield group+"/"+name,create(Path(temp),name)


def inventory():
    return {case:sha256(path.read_bytes()).hexdigest() for case,path in sources()}


if __name__=="__main__":
    clips.cv.setNumThreads(1)
    hashes=inventory()
    if hashes!=inventory():
        raise ValueError("Encoded sources changed between repeated runs")
    for case,digest in hashes.items():
        print(digest,case)
