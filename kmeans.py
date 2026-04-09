import os
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import cv2

# --- 1. FONCTION DE BASE : CLASSEMENT DU DOSSIER PAR GROUPES ---
def calculer_clusters(dossier_images, n_clusters=3):
    donnees = []
    noms_fichiers = []

    if not os.path.exists(dossier_images):
        return {}

    for fichier in os.listdir(dossier_images):
        if fichier.lower().endswith(('.png', '.jpg', '.jpeg')) and not fichier.startswith('seg_'):
            chemin = os.path.join(dossier_images, fichier)
            try:
                with Image.open(chemin) as img:
                    W, L = img.size
                    img_rgb = img.convert('RGB')
                    pixels = np.array(img_rgb)
                    R, G, B = np.mean(pixels, axis=(0, 1))
                    donnees.append([L, W, R, G, B])
                    noms_fichiers.append(fichier)
            except Exception as e:
                print(f"Erreur sur {fichier}: {e}")

    if len(donnees) < n_clusters:
        return {0: noms_fichiers}

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = kmeans.fit_predict(donnees)

    groupes = {i: [] for i in range(n_clusters)}
    for j in range(len(noms_fichiers)):
        groupes[labels[j]].append(noms_fichiers[j])
    
    return groupes


# --- 2. FONCTION : SEGMENTATION SÉQUENTIELLE (DROITE À GAUCHE) ---
def calculer_clusters_image(chemin_image, n_clusters=3):
    img = cv2.imread(chemin_image)
    if img is None:
        return None
    
    h, w, _ = img.shape
    image_finale = np.zeros_like(img)
    
    # Définition des tiers : [0, 1/3, 2/3, total]
    limites = [0, w // 3, (2 * w) // 3, w]
    
    # On parcourt les indices [2, 1, 0] pour aller de droite à gauche
    for i in [2, 1, 0]:
        start_x = limites[i]
        end_x = limites[i+1]
        
        # Extraction de la bande
        bande = img[:, start_x:end_x]
        
        # Correction Luminosité
        bande_yuv = cv2.cvtColor(bande, cv2.COLOR_BGR2YUV)
        bande_yuv[:,:,0] = cv2.equalizeHist(bande_yuv[:,:,0])
        bande_corr = cv2.cvtColor(bande_yuv, cv2.COLOR_YUV2BGR)
        
        # Préparation Features
        bande_blur = cv2.GaussianBlur(bande_corr, (5, 5), 0)
        h_b, w_b, _ = bande_blur.shape
        bande_rgb = cv2.cvtColor(bande_blur, cv2.COLOR_BGR2RGB)

        yy, xx = np.mgrid[0:h_b, 0:w_b]
        coords = np.column_stack((xx.ravel() / w_b * 255, yy.ravel() / h_b * 255))
        pixels = bande_rgb.reshape((-1, 3))
        
        # IA K-Means
        features = np.hstack((pixels, coords)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(features, n_clusters, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        centers_colors = np.uint8(centers[:, :3])
        res = centers_colors[labels.flatten()]
        bande_res = res.reshape((bande_rgb.shape))
        
        # Insertion dans le résultat final
        image_finale[:, start_x:end_x] = cv2.cvtColor(bande_res, cv2.COLOR_RGB2BGR)

    # Sauvegarde
    nom_resultat = "seg_" + os.path.basename(chemin_image)
    chemin_resultat = os.path.join('static/uploads', nom_resultat)
    cv2.imwrite(chemin_resultat, image_finale)
    
    return nom_resultat