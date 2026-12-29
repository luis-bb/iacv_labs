"""Descarregar os dados do ensaio com pedidos HTTP parciais. Sem extrair ZIP para a raiz."""

import hashlib
from pathlib import Path

import requests

ROOT = Path("data/external")
RA = "https://zenodo.org/records/6407460/files/"
B3D = "https://drive.usercontent.google.com/download?id=1v2Go30iTtbNDnOcmoSPueF4Mp93P5Lbg&export=download&confirm=t"
HF = "https://huggingface.co/datasets/"
MOT = HF + "vanthanh/VisDrone2019-MOT/resolve/main/VisDrone2019-MOT-val.zip"
DET = HF + "myn0908/Visdrone2019DET/resolve/main/VisDrone2019-DET-val.zip"


def fetch_once(name, url, first, length, expected):
    dst = ROOT / name

    def validate(file):
        if not file.exists() or file.stat().st_size < length:
            return False
        digest = hashlib.sha256()
        with file.open("rb") as f:
            remaining = length
            while remaining:
                chunk = f.read(min(remaining, 2**20))
                if not chunk:
                    return False
                digest.update(chunk)
                remaining -= len(chunk)
        return digest.hexdigest() == expected

    if validate(dst):
        print(name, "OK")
        return
    if dst.exists():
        raise ValueError(f"{dst} diverge da referência. Preserva-o noutro local antes de repetir.")
    part = dst.with_suffix(dst.suffix + ".tmp")
    with requests.get(
        url, headers={"Range": f"bytes={first}-{first + length - 1}"}, stream=True, timeout=120
    ) as r:
        r.raise_for_status()
        if first and not r.headers.get("Content-Range", "").startswith(f"bytes {first}-"):
            raise IOError(f"Intervalo indisponível para {name}")
        with part.open("wb") as f:
            for chunk in r.iter_content(2**19):
                f.write(chunk[: length - f.tell()])
                if f.tell() == length:
                    break
    if not validate(part):
        raise IOError(f"Conteúdo diferente para {name}. Verifica o acesso à fonte.")
    part.replace(dst)
    print(name, length, flush=True)


def fetch(*args):
    import time
    for attempt in range(5):
        try:
            return fetch_once(*args)
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(3 * 2 ** attempt)


def wide():
    import json
    extended = json.loads(Path(__file__).with_name("sources.json").read_text())
    for name, (size, digest) in extended.items():
        first = 0
        if name.startswith("ra"):
            url = RA + "original.tar.xz"
            first = int(name[2:-5]) * 100 * 2**20
        elif name == "b3d.zip":
            url = B3D
            if (ROOT / name).exists() and (ROOT / name).stat().st_size < size:
                name = "b3d_full.zip"
        else:
            url = DET.replace("-val.zip", "-train.zip")
        fetch(name, url, first, size, digest)
        if url == B3D and not (ROOT / "b3d_val.part").exists():
            with (ROOT / name).open("rb") as fp:
                fp.seek(1321870582)
                (ROOT / "b3d_val.part").write_bytes(fp.read(3441715))


if __name__ == "__main__":
    import sys
    ROOT.mkdir(parents=True, exist_ok=True)
    if "--wide" in sys.argv:
        wide()
    fetch(
        "data.csv",
        RA + "data.csv",
        0,
        60368610,
        "d958ea80c44a3d3fd6e5f87e4d055399e577fb06e3bc6f36215dd0f821333e93",
    )
    fetch(
        "roundabouts.csv",
        RA + "roundabouts.csv",
        0,
        2288,
        "0e53f83a28b519cd55d51f05d9c872a3d7c1e6176aea9877e3a5a59e847fd916",
    )
    fetch(
        "original.part",
        RA + "original.tar.xz",
        0,
        104857600,
        "ed880c586f4bd8662d8c7cfd5e2fea5b76cb96a2e1d5b1d69a88cb4144d10ed8",
    )
    fetch(
        "more.part",
        RA + "original.tar.xz",
        104857600,
        209715200,
        "07a9174054c4f0437e94dd83c894852c2628247872e488fc33027d803fbb960a",
    )
    fetch(
        "det.zip",
        DET,
        0,
        81638851,
        "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9",
    )
    fetch(
        "b3d.zip",
        B3D,
        0,
        268435456,
        "a89e07d4cbd52a828b0a91d63c085ab5f80ff3d878e5e6c5ca46e711c0d5a438",
    )
    fetch(
        "mot.zip",
        MOT,
        0,
        115343360,
        "13c4f8662ed0614477acd16b8f52bd8ece5cdf145dbd8cf2f324629104a64491",
    )
    fetch(
        "mot_0137.part",
        MOT,
        229527782,
        22576295,
        "ec3cc8a9330bc23104f1c87ed6d49aa9493e55a0679698c3410a7460773284c7",
    )
    fetch(
        "mot_0182.part",
        MOT,
        333768497,
        10426840,
        "660a02d7e2d97c09ce08c44c7b5da1800a78099fdca53eeb47c0c31c41ed9ed5",
    )
    fetch(
        "mot_0268.part",
        MOT,
        407010308,
        54730196,
        "52cef599509fba95b52419eb4ee2a88d99c369ba1b993cc20e325c0d665f7e74",
    )
    fetch(
        "mot_0305.part",
        MOT,
        1507561845,
        11741166,
        "72d5d2bff58508471e631d0737e6579e0a4f6744c751259a4c62b69d6501a2ca",
    )
    fetch(
        "mot_0339.part",
        MOT,
        1549839794,
        8760866,
        "c63691296b9068561cc2ea75c0b0b8559a05a615df7f744c8a8d68df992794cd",
    )
    fetch(
        "b3d_val.part",
        B3D,
        1321870582,
        3441715,
        "1b8aced5280637e09fe0d952da11919d613930c901c1b533fb319ef73bfce303",
    )
