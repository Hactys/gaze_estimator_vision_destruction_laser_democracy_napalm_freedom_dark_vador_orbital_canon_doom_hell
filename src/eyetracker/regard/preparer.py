"""Préparation des poids : téléchargement vérifié et conversion en ONNX (demande torch).

    eyetracker-regard preparer NOM [NOM...]      # ou « tous »

À lancer dans un environnement qui a torch, onnx et safetensors (extra `regard-conversion`), une
seule fois par machine ; l'application n'a ensuite besoin que d'onnxruntime.

Sécurité : les poids téléchargés sont des données non fiables.
- chaque fichier va dans son propre dossier models/regard/telechargements/<nom>/ (hors git) ;
- la taille est vérifiée avant le téléchargement (TAILLE_MAX) ;
- safetensors est lu tel quel ; un fichier pickle (.pt) ne l'est qu'avec torch.load(weights_only=True) ;
- aucun script venu des dépôts des auteurs n'est exécuté : les architectures sont réécrites ici, et
  les poids chargés en mode strict (toute clé manquante ou en trop est une erreur).
Un fichier ONNX déjà fourni par l'auteur est vérifié (un seul fichier, pas de données externes) puis
copié.
"""
import hashlib
import json
import shutil
import urllib.request

from .estimateurs import DOSSIER_REGARD, MODELES, ErreurModele

TAILLE_MAX = 400_000_000
URLS = {
    "eth-xgaze-r18": "https://huggingface.co/hysts/ptgaze-eth-xgaze-resnet18/resolve/main/model.safetensors",
    "gazetr": "https://drive.usercontent.google.com/download?id=1WEiKZ8Ga0foNmxM7xFabI4D5ajThWAWj&export=download&confirm=t",
    "mpiifacegaze-r14": "https://huggingface.co/hysts/ptgaze-mpiifacegaze-resnet-simple/resolve/main/model.safetensors",
    "l2cs-r50": "https://huggingface.co/py-feat/l2cs/resolve/main/l2cs_gaze360_resnet50.safetensors",
}
# dossiers de téléchargement (un par source)
DOSSIERS = {"eth-xgaze-r18": "ptgaze_eth_xgaze_resnet18", "gazetr": "gazetr", "mpiifacegaze-r14": "ptgaze_mpiifacegaze",
            "l2cs-r50": "l2cs_pyfeat", "mobilegaze-r18": "yakhyo_resnet18", "mobilegaze-r50": "yakhyo_resnet50",
            "mobilegaze-mnv2": "yakhyo_mobilenetv2", "mobilegaze-mobileone": "yakhyo_mobileone_s0"}


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def telecharger(nom):
    """Fichier source du modèle, téléchargé s'il manque (taille vérifiée d'abord)."""
    spec = MODELES[nom]
    dossier = DOSSIER_REGARD / "telechargements" / DOSSIERS[nom]
    chemin = dossier / spec.fichier_source
    if chemin.exists():
        return chemin
    url = URLS.get(nom, spec.source)
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
        taille = int(r.headers.get("Content-Length") or 0)
    if not 0 < taille <= TAILLE_MAX:
        raise ErreurModele(f"{nom} : taille annoncée {taille} octets, refusée (max {TAILLE_MAX})")
    dossier.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(chemin.suffix + ".part")
    print(f"Téléchargement de {url} ({taille / 1e6:.0f} Mo)…")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        lu = 0
        for bloc in iter(lambda: r.read(1 << 20), b""):
            lu += len(bloc)
            if lu > TAILLE_MAX:
                raise ErreurModele(f"{nom} : fichier plus gros qu'annoncé, abandon")
            f.write(bloc)
    tmp.replace(chemin)
    return chemin


# --- Architectures (réécrites d'après les dépôts des auteurs) -------------------------------------
def _architecture(nom):
    import torch
    import torchvision
    from torch import nn

    if nom == "resnet18_timm":            # ptgaze ETH-XGaze : timm resnet18, 2 sorties (pitch, yaw)
        return torchvision.models.resnet18(num_classes=2)

    if nom == "resnet_simple":            # ptgaze MPIIFaceGaze : ResNet-18 tronqué + poids spatiaux
        class Extracteur(torchvision.models.ResNet):
            def __init__(self):
                super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 1])
                del self.layer4, self.avgpool, self.fc

            def forward(self, x):
                x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
                return self.layer3(self.layer2(self.layer1(x)))

        class Simple(nn.Module):
            def __init__(self):
                super().__init__()
                self.feature_extractor = Extracteur()
                self.conv = nn.Conv2d(256, 1, kernel_size=1)
                self.fc = nn.Linear(256 * 14 ** 2, 2)

            def forward(self, x):
                x = self.feature_extractor(x)
                x = x * torch.relu(self.conv(x))
                return self.fc(x.flatten(1))
        return Simple()

    if nom == "l2cs_resnet50":            # L2CS-Net : ResNet-50, deux têtes de 90 classes
        class L2cs(torchvision.models.ResNet):
            def __init__(self):
                super().__init__(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3])
                del self.fc
                self.fc_yaw_gaze = nn.Linear(2048, 90)
                self.fc_pitch_gaze = nn.Linear(2048, 90)
                self.fc_finetune = nn.Linear(2048 + 3, 3)   # inutilisée, présente dans les poids

            def forward(self, x):
                x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
                x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
                x = torch.flatten(self.avgpool(x), 1)
                return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)
        return L2cs()

    if nom == "gazetr":                   # GazeTR-Hybrid : ResNet-18 -> 32 cartes 7×7 -> 6 couches de transformeur
        class Base(torchvision.models.ResNet):
            def __init__(self):
                super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2])
                del self.avgpool, self.fc
                self.conv = nn.Sequential(nn.Conv2d(512, 32, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))

            def forward(self, x):
                x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
                x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
                return self.conv(x)

        class Couche(nn.Module):
            def __init__(self, d=32, tetes=8, ff=512):
                super().__init__()
                self.self_attn = nn.MultiheadAttention(d, tetes)
                self.linear1, self.linear2 = nn.Linear(d, ff), nn.Linear(ff, d)
                self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

            def forward(self, src, pos):
                q = src + pos.unsqueeze(1)
                src = self.norm1(src + self.self_attn(q, q, value=src)[0])
                return self.norm2(src + self.linear2(torch.relu(self.linear1(src))))

        class Encodeur(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Couche() for _ in range(6)])
                self.norm = nn.LayerNorm(32)

            def forward(self, x, pos):
                for c in self.layers:
                    x = c(x, pos)
                return self.norm(x)

        class GazeTR(nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = Base()
                self.encoder = Encodeur()
                self.cls_token = nn.Parameter(torch.zeros(1, 1, 32))
                self.pos_embedding = nn.Embedding(50, 32)
                self.feed = nn.Linear(32, 2)

            def forward(self, x):
                f = self.base_model(x).flatten(2).permute(2, 0, 1)        # (49, lot, 32)
                f = torch.cat([self.cls_token.expand(1, f.shape[1], 32), f], 0)
                f = self.encoder(f, self.pos_embedding.weight)
                return self.feed(f[0])
        return GazeTR()
    raise ValueError(nom)


def _charger_poids(chemin):
    if chemin.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(chemin))
    import torch
    d = torch.load(str(chemin), map_location="cpu", weights_only=True)   # jamais de pickle arbitraire
    return d.get("model_state", d.get("state_dict", d)) if isinstance(d, dict) else d


def _verifier_onnx(chemin):
    import onnx
    m = onnx.load(str(chemin), load_external_data=False)
    for t in m.graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            raise ErreurModele(f"{chemin} référence des données externes : refusé")
    onnx.checker.check_model(m)
    return m


def gflops_onnx(chemin, taille):
    """Opérations (2 × multiplications-additions) des Conv, Gemm et MatMul, par inférence d'images."""
    import onnx
    from onnx import shape_inference
    m = shape_inference.infer_shapes(onnx.load(str(chemin)))
    formes = {}
    for v in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input):
        dims = [d.dim_value or 1 for d in v.type.tensor_type.shape.dim]
        formes[v.name] = dims
    poids = {t.name: list(t.dims) for t in m.graph.initializer}
    total = 0
    for n in m.graph.node:
        if n.op_type == "Conv" and n.input[1] in poids and n.output[0] in formes:
            w, out = poids[n.input[1]], formes[n.output[0]]
            total += int(_prod(out)) * int(_prod(w[1:]))
        elif n.op_type in ("Gemm", "MatMul") and n.output[0] in formes:
            b = poids.get(n.input[1]) or formes.get(n.input[1])
            if b:
                total += int(_prod(formes[n.output[0]])) * int(b[0] if n.op_type == "Gemm" and len(b) == 2 else b[-2])
    return 2 * total / 1e9


def _prod(v):
    r = 1
    for x in v:
        r *= x
    return r


def preparer(nom, fils=2):
    """Télécharge (si besoin) et convertit le modèle `nom` en models/regard/<nom>.onnx."""
    spec = MODELES[nom]
    source = telecharger(nom)
    sortie = spec.fichier
    sortie.parent.mkdir(parents=True, exist_ok=True)
    if spec.architecture == "onnx":
        _verifier_onnx(source)
        shutil.copyfile(source, sortie)
    else:
        import torch
        torch.set_num_threads(fils)
        modele = _architecture(spec.architecture)
        modele.load_state_dict(_charger_poids(source), strict=True)
        modele.eval()
        x = torch.zeros(1, 3, spec.taille, spec.taille)
        noms = ["yaw", "pitch"] if spec.sortie == "bins" else ["regard"]
        with torch.no_grad():
            torch.onnx.export(modele, (x,), str(sortie), input_names=["image"], output_names=noms,
                              opset_version=17, dynamo=False)
        _verifier_onnx(sortie)
    infos = {"nom": nom, "source": URLS.get(nom, spec.source), "sha256_source": sha256(source),
             "octets_source": source.stat().st_size, "octets_onnx": sortie.stat().st_size,
             "sha256_onnx": sha256(sortie)}
    try:
        infos["gflops"] = round(gflops_onnx(sortie, spec.taille), 2)
    except Exception as e:  # noqa: BLE001 : le décompte est indicatif
        print(f"{nom} : décompte des opérations impossible ({e})")
    sortie.with_suffix(".json").write_text(json.dumps(infos, indent=2, ensure_ascii=False))
    print(f"{nom} : {sortie} ({infos['octets_onnx'] / 1e6:.1f} Mo)")
    return sortie
