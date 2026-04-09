import os
import cv2
import json
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

FICHIER_ANNOTATIONS = "annotations.json"


def charger_annotations():
    if not os.path.exists(FICHIER_ANNOTATIONS):
        return []
    try:
        with open(FICHIER_ANNOTATIONS, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def annotations_pour_image(nom_image):
    toutes = charger_annotations()
    return [a for a in toutes if a.get("image") == nom_image]


def construire_stats_annotations(nom_image, scale, zone_y1):
    anns = annotations_pour_image(nom_image)

    bateaux = []
    bouees = []
    faux = []

    for a in anns:
        x_small = int(a["x"] * scale)
        y_small = int(a["y"] * scale) - zone_y1
        w_small = max(4, int(a.get("w", 14) * scale))
        h_small = max(4, int(a.get("h", 14) * scale))
        label = a.get("label", "faux")

        obj = {
            "cx": x_small,
            "cy": y_small,
            "w": w_small,
            "h": h_small,
            "label": label
        }

        if label == "bateau":
            bateaux.append(obj)
        elif label == "bouee":
            bouees.append(obj)
        elif label == "faux":
            faux.append(obj)

    def moyenne_taille(liste, default_w, default_h):
        if not liste:
            return default_w, default_h
        return (
            int(np.mean([x["w"] for x in liste])),
            int(np.mean([x["h"] for x in liste]))
        )

    return {
        "bateaux": bateaux,
        "bouees": bouees,
        "faux": faux,
        "taille_bateau": moyenne_taille(bateaux, 14, 10),
        "taille_bouee": moyenne_taille(bouees, 10, 10)
    }


def calculer_clusters(dossier_images, n_clusters=3):
    donnees = []
    noms_fichiers = []

    if not os.path.exists(dossier_images):
        return {}

    for fichier in os.listdir(dossier_images):
        if (
            fichier.lower().endswith((".png", ".jpg", ".jpeg"))
            and not fichier.startswith("res_")
            and not fichier.startswith("progress_")
        ):
            chemin = os.path.join(dossier_images, fichier)

            with Image.open(chemin) as img:
                img = img.convert("RGB")
                pixels = np.array(img)

                r, g, b = np.mean(pixels, axis=(0, 1))
                h, w = pixels.shape[:2]

                donnees.append([h, w, r, g, b])
                noms_fichiers.append(fichier)

    if len(donnees) == 0:
        return {}

    if len(donnees) < n_clusters:
        return {0: noms_fichiers}

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = kmeans.fit_predict(donnees)

    groupes = {i: [] for i in range(n_clusters)}
    for i, nom in enumerate(noms_fichiers):
        groupes[labels[i]].append(nom)

    return groupes


def _segmenter_bande(bande, n_clusters):
    pixels = bande.reshape((-1, 3))
    pixels = np.float32(pixels)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 35, 0.5)

    _, labels, centers = cv2.kmeans(
        pixels,
        n_clusters,
        None,
        criteria,
        2,
        cv2.KMEANS_PP_CENTERS
    )

    centers = np.uint8(centers)
    segmented_data = centers[labels.flatten()]
    segmented_bande = segmented_data.reshape(bande.shape)

    labels_2d = labels.reshape((bande.shape[0], bande.shape[1]))
    return segmented_bande, labels_2d, centers


def est_proche_faux(cx, cy, faux_annotations, seuil=18):
    for a in faux_annotations:
        dx = cx - a["cx"]
        dy = cy - a["cy"]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist <= seuil:
            return True
    return False


def classer_detection(cx, cy, ww, hh, stats):
    # Si proche d'une annotation validée, on reprend ce label
    for a in stats["bateaux"]:
        dx = cx - a["cx"]
        dy = cy - a["cy"]
        if (dx * dx + dy * dy) ** 0.5 <= 16:
            return "bateau"

    for a in stats["bouees"]:
        dx = cx - a["cx"]
        dy = cy - a["cy"]
        if (dx * dx + dy * dy) ** 0.5 <= 16:
            return "bouee"

    # Sinon classification simple par taille
    wb, hb = stats["taille_bateau"]
    wq, hq = stats["taille_bouee"]

    dist_bateau = abs(ww - wb) + abs(hh - hb)
    dist_bouee = abs(ww - wq) + abs(hh - hq)

    if dist_bouee < dist_bateau:
        return "bouee"
    return "bateau"


def fusionner_detections(detections, distance_max=8):
    if not detections:
        return []

    utilises = [False] * len(detections)
    resultat = []

    for i in range(len(detections)):
        if utilises[i]:
            continue

        base = detections[i]
        groupe = [base]
        utilises[i] = True

        for j in range(i + 1, len(detections)):
            if utilises[j]:
                continue

            dx = base["cx"] - detections[j]["cx"]
            dy = base["cy"] - detections[j]["cy"]
            dist = (dx * dx + dy * dy) ** 0.5

            if dist <= distance_max and base["label"] == detections[j]["label"]:
                groupe.append(detections[j])
                utilises[j] = True

        resultat.append({
            "cx": int(np.mean([g["cx"] for g in groupe])),
            "cy": int(np.mean([g["cy"] for g in groupe])),
            "w": int(np.mean([g["w"] for g in groupe])),
            "h": int(np.mean([g["h"] for g in groupe])),
            "label": groupe[0]["label"],
            "source": groupe[0].get("source", "auto")
        })

    return resultat


def ajouter_annotations_valides(detections, stats):
    resultat = detections[:]

    for a in stats["bateaux"] + stats["bouees"]:
        deja = False
        for d in resultat:
            dx = d["cx"] - a["cx"]
            dy = d["cy"] - a["cy"]
            if (dx * dx + dy * dy) ** 0.5 <= 12:
                deja = True
                break

        if not deja:
            resultat.append({
                "cx": a["cx"],
                "cy": a["cy"],
                "w": a["w"],
                "h": a["h"],
                "label": a["label"],
                "source": "manuel"
            })

    return resultat


def detecter_objets_dans_bande(
    bande_originale,
    labels_2d,
    centers,
    x_offset_global,
    y_offset_global,
    autoriser_detection,
    stats
):
    detections = []

    if not autoriser_detection:
        return detections

    h, w = bande_originale.shape[:2]

    y1 = int(h * 0.22)
    y2 = int(h * 0.74)

    roi_originale = bande_originale[y1:y2, :]
    roi_labels = labels_2d[y1:y2, :]

    if roi_originale.size == 0:
        return detections

    scores = []
    for i, c in enumerate(centers):
        b, g, r = c
        score = (int(b) + int(g)) - int(r)
        presence = int(np.sum(roi_labels == i))
        scores.append((score, presence, i))

    scores.sort(key=lambda x: (x[0], x[1]), reverse=True)
    eau_label = scores[0][2]

    b, g, r = centers[eau_label]
    score_eau = (int(b) + int(g)) - int(r)
    if score_eau < 20:
        return detections

    mask_eau = (roi_labels == eau_label).astype(np.uint8) * 255

    kernel_eau = np.ones((2, 2), np.uint8)
    mask_eau = cv2.morphologyEx(mask_eau, cv2.MORPH_CLOSE, kernel_eau)

    coupe_horizon = int(mask_eau.shape[0] * 0.08)
    if coupe_horizon > 0:
        mask_eau[:coupe_horizon, :] = 0

    roi_gray = cv2.cvtColor(roi_originale, cv2.COLOR_BGR2GRAY)

    # Détection simple : objets blancs sur l'eau
    bright_mask = cv2.inRange(roi_gray, 145, 255)

    candidats = cv2.bitwise_and(bright_mask, mask_eau)

    kernel_candidats = np.ones((2, 2), np.uint8)
    candidats = cv2.morphologyEx(candidats, cv2.MORPH_OPEN, kernel_candidats)

    num_labels, _, stats_cc, centroids = cv2.connectedComponentsWithStats(
        candidats, connectivity=8
    )

    for i in range(1, num_labels):
        x, y, ww, hh, area = stats_cc[i]
        cx, cy = centroids[i]

        if area < 2:
            continue
        if area > 90:
            continue
        if ww < 1 or hh < 1:
            continue
        if ww > 20 or hh > 20:
            continue

        ratio = max(ww, hh) / (min(ww, hh) + 1)
        if ratio > 4:
            continue

        cx = int(cx)
        cy = int(cy)

        if cy < 0 or cy >= mask_eau.shape[0] or cx < 0 or cx >= mask_eau.shape[1]:
            continue
        if mask_eau[cy, cx] == 0:
            continue

        gx = cx + x_offset_global
        gy = cy + y1 + y_offset_global

        if est_proche_faux(gx, gy, stats["faux"], seuil=18):
            continue

        label = classer_detection(gx, gy, ww, hh, stats)

        detections.append({
            "cx": gx,
            "cy": gy,
            "w": ww,
            "h": hh,
            "label": label,
            "source": "auto"
        })

    return detections


def dessiner_detections(image, detections, zone_y1):
    for d in detections:
        cx = d["cx"]
        cy = d["cy"]
        ww = d["w"]
        hh = d["h"]
        label = d["label"]

        demi = max(4, min(10, int(max(ww, hh)) + 1))

        if label == "bateau":
            couleur = (0, 0, 255)      # rouge
        elif label == "bouee":
            couleur = (0, 165, 255)    # orange
        else:
            couleur = (128, 128, 128)  # gris

        cv2.rectangle(
            image,
            (cx - demi, cy + zone_y1 - demi),
            (cx + demi, cy + zone_y1 + demi),
            couleur,
            2
        )

        cv2.putText(
            image,
            label,
            (cx - demi, cy + zone_y1 - demi - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            couleur,
            1,
            cv2.LINE_AA
        )


def calculer_clusters_image_progressif(chemin_image, n_clusters=7, progress_callback=None):
    img = cv2.imread(chemin_image)

    if img is None:
        return None

    nom_base = os.path.basename(chemin_image)

    journal_path = "journal_detection.txt"
    with open(journal_path, "w", encoding="utf-8") as f:
        f.write("Journal des detections d'objets\n")
        f.write("=================================\n")
        f.write(f"Image analysee : {nom_base}\n")
        f.write(f"Nombre de classes K : {n_clusters}\n\n")

    scale = 0.65
    img_small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    img_small = cv2.bilateralFilter(img_small, 7, 50, 50)

    h, w = img_small.shape[:2]

    zone_y1 = int(h * 0.10)
    zone_y2 = int(h * 0.82)

    stats_annotations = construire_stats_annotations(nom_base, scale, zone_y1)

    img_zone = img_small[zone_y1:zone_y2, :].copy()
    wz = img_zone.shape[1]

    resultat_zone = np.zeros_like(img_zone)

    limites = [0, wz // 3, (2 * wz) // 3, wz]
    ordre = [2, 1, 0]
    noms_bandes = {2: "droite", 1: "centre", 0: "gauche"}

    total_steps = 3
    all_detections = []

    dossier_sortie = "static/uploads"
    os.makedirs(dossier_sortie, exist_ok=True)

    for step_index, idx in enumerate(ordre, start=1):
        x_start = limites[idx]
        x_end = limites[idx + 1]

        bande = img_zone[:, x_start:x_end].copy()
        nom_bande = noms_bandes[idx]

        segmented_bande, labels_bande, centers_bande = _segmenter_bande(bande, n_clusters)

        # détection seulement centre + droite
        autoriser_detection = idx in [2, 1]

        detections = detecter_objets_dans_bande(
            bande_originale=bande,
            labels_2d=labels_bande,
            centers=centers_bande,
            x_offset_global=x_start,
            y_offset_global=0,
            autoriser_detection=autoriser_detection,
            stats=stats_annotations
        )

        all_detections.extend(detections)
        all_detections = fusionner_detections(all_detections, distance_max=8)
        all_detections = ajouter_annotations_valides(all_detections, stats_annotations)

        resultat_zone[:, x_start:x_end] = segmented_bande

        resultat_temp = img_small.copy()
        resultat_temp[zone_y1:zone_y2, :] = resultat_zone

        dessiner_detections(resultat_temp, all_detections, zone_y1)

        cv2.rectangle(
            resultat_temp,
            (0, zone_y1),
            (w - 1, zone_y2 - 1),
            (255, 255, 0),
            2
        )

        cv2.putText(
            resultat_temp,
            f"Chargement : tiers {step_index}/{total_steps}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        resultat_affichage = cv2.resize(
            resultat_temp,
            (img.shape[1], img.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        nom_progress = f"progress_{nom_base}"
        chemin_progress = os.path.join(dossier_sortie, nom_progress)
        cv2.imwrite(chemin_progress, resultat_affichage)

        with open(journal_path, "a", encoding="utf-8") as f:
            f.write(f"--- Bande {nom_bande} (etape {step_index}/{total_steps}) ---\n")
            f.write(f"Detection active : {'oui' if autoriser_detection else 'non'}\n")
            f.write(f"Detections cumulees : {len(all_detections)}\n\n")

        if progress_callback:
            progress_callback(nom_progress, step_index, total_steps)

    resultat_final = img_small.copy()
    resultat_final[zone_y1:zone_y2, :] = resultat_zone

    dessiner_detections(resultat_final, all_detections, zone_y1)

    cv2.rectangle(
        resultat_final,
        (0, zone_y1),
        (w - 1, zone_y2 - 1),
        (255, 255, 0),
        2
    )

    nb_bateaux = len([d for d in all_detections if d["label"] == "bateau"])
    nb_bouees = len([d for d in all_detections if d["label"] == "bouee"])

    cv2.putText(
        resultat_final,
        f"Bateaux : {nb_bateaux} | Bouees : {nb_bouees}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    resultat_final = cv2.resize(
        resultat_final,
        (img.shape[1], img.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    with open(journal_path, "a", encoding="utf-8") as f:
        f.write("--- Detections finales ---\n")
        if len(all_detections) == 0:
            f.write("Aucun objet detecte.\n")
        else:
            for i, d in enumerate(all_detections, start=1):
                f.write(
                    f"Objet {i} -> label: {d['label']}, centre: ({d['cx']}, {d['cy']}), taille approx: {d['w']}x{d['h']}, source: {d['source']}\n"
                )
        f.write(f"\nTotal objets detectes : {len(all_detections)}\n")
        f.write(f"Total bateaux : {nb_bateaux}\n")
        f.write(f"Total bouees : {nb_bouees}\n")

    nom_resultat = f"res_{nom_base}"
    chemin_resultat = os.path.join(dossier_sortie, nom_resultat)
    cv2.imwrite(chemin_resultat, resultat_final)

    if progress_callback:
        progress_callback(nom_resultat, total_steps, total_steps)

    return nom_resultat