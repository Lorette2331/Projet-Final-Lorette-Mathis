import os
import uuid
import json
import threading
from flask import Flask, render_template, request, jsonify, redirect, url_for
from kmeans import calculer_clusters_image_progressif

app = Flask(__name__)

# Configuration des dossiers
CHEMIN_IMAGES = os.path.join('static', 'uploads')
FICHIER_ANNOTATIONS = "annotations.json"
TASKS = {}

# Création du dossier uploads s'il n'existe pas
os.makedirs(CHEMIN_IMAGES, exist_ok=True)

# -----------------------------
# Gestion des annotations
# -----------------------------

def charger_annotations():
    if not os.path.exists(FICHIER_ANNOTATIONS):
        return []
    try:
        with open(FICHIER_ANNOTATIONS, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def sauvegarder_annotations(annotations):
    try:
        with open(FICHIER_ANNOTATIONS, "w", encoding="utf-8") as f:
            json.dump(annotations, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Erreur sauvegarde : {e}")

# -----------------------------
# Routes des pages
# -----------------------------

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/map")
def afficher_ma_carte():
    return render_template("map.html")

@app.route("/repertoire")
def repertoire():
    # Liste les images originales uniquement
    images = [
        f for f in os.listdir(CHEMIN_IMAGES)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        and not f.startswith(("res_", "progress_"))
    ]
    return render_template("repertoire.html", images=images)

@app.route("/verrous")
def verrous():
    return render_template("verrous.html")

# -----------------------------
# Upload d'images
# -----------------------------

@app.route("/upload_images", methods=["POST"])
def upload_images():
    fichiers = request.files.getlist("images")
    for f in fichiers:
        if f and f.filename != "":
            if f.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                chemin = os.path.join(CHEMIN_IMAGES, f.filename)
                f.save(chemin)
    return redirect(url_for("repertoire"))

# -----------------------------
# Système d'annotations (Ajax)
# -----------------------------

@app.route("/save_annotation", methods=["POST"])
def save_annotation():
    data = request.get_json()
    if not data:
        return jsonify({"status": "error", "message": "Pas de données"}), 400
    
    annotations = charger_annotations()
    annotations.append(data)
    sauvegarder_annotations(annotations)
    return jsonify({"status": "ok"})

@app.route("/get_annotations/<image_name>")
def get_annotations(image_name):
    annotations = charger_annotations()
    # Sécurité : on vérifie que "image" existe dans l'annotation
    image_annotations = [
        a for a in annotations if isinstance(a, dict) and a.get("image") == image_name
    ]
    return jsonify(image_annotations)

# -----------------------------
# Traitement K-means (Background)
# -----------------------------

def worker_traitement(task_id, chemin_image, nom_image, n_clusters):
    try:
        TASKS[task_id]["status"] = "running"

        def callback(progress_filename, step, total_steps):
            TASKS[task_id]["progress_image"] = progress_filename
            TASKS[task_id]["step"] = step
            TASKS[task_id]["total_steps"] = total_steps

        # Appel de la fonction dans kmeans.py
        nom_resultat = calculer_clusters_image_progressif(
            chemin_image=chemin_image,
            n_clusters=n_clusters,
            progress_callback=callback
        )

        TASKS[task_id]["status"] = "done"
        TASKS[task_id]["result_image"] = nom_resultat

    except Exception as e:
        TASKS[task_id]["status"] = "error"
        TASKS[task_id]["error"] = str(e)
        print(f"Erreur Task {task_id}: {e}")

# -----------------------------
# Page K-means
# -----------------------------

@app.route("/clusters", methods=["GET", "POST"])
def clusters():
    images_dispo = [
        f for f in os.listdir(CHEMIN_IMAGES)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        and not f.startswith(("res_", "progress_"))
    ]

    image_en_cours = None
    task_id = None
    k_utilise = 6

    if request.method == "POST":
        image_en_cours = request.form.get("nom_image")
        k_input = request.form.get("n_clusters")

        if k_input:
            try:
                k_utilise = int(k_input)
            except ValueError:
                k_utilise = 6

        if image_en_cours:
            chemin_complet = os.path.join(CHEMIN_IMAGES, image_en_cours)
            task_id = str(uuid.uuid4())

            TASKS[task_id] = {
                "status": "pending",
                "progress_image": None,
                "result_image": None,
                "step": 0,
                "total_steps": 3,
                "error": None
            }

            # Lancement du thread pour ne pas bloquer le site
            thread = threading.Thread(
                target=worker_traitement,
                args=(task_id, chemin_complet, image_en_cours, k_utilise),
                daemon=True
            )
            thread.start()

    return render_template(
        "clusters.html",
        images_dispo=images_dispo,
        image_en_cours=image_en_cours,
        task_id=task_id,
        k_utilise=k_utilise
    )

@app.route("/task_status/<task_id>")
def task_status(task_id):
    task = TASKS.get(task_id)
    if not task:
        return jsonify({"status": "not_found"})
    return jsonify(task)

# -----------------------------
# Lancement
# -----------------------------

if __name__ == "__main__":
    print(">>> Serveur démarré sur http://127.0.0.1:5001")
    app.run(debug=True, port=5001, threaded=True)

    