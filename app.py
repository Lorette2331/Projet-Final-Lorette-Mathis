import os
from flask import Flask, render_template, request
from kmeans import calculer_clusters, calculer_clusters_image 

app = Flask(__name__)

CHEMIN_IMAGES = 'static/uploads'

@app.route('/')
def home():
    return render_template("index.html")

@app.route("/map")
def afficher_ma_carte():
    return render_template("map.html")

@app.route("/repertoire")
def repertoire():
    if not os.path.exists(CHEMIN_IMAGES):
        os.makedirs(CHEMIN_IMAGES)
    images = [f for f in os.listdir(CHEMIN_IMAGES) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return render_template("repertoire.html", images=images)

@app.route("/clusters", methods=['GET', 'POST'])
def clusters():
    if not os.path.exists(CHEMIN_IMAGES):
        os.makedirs(CHEMIN_IMAGES)
        
    # On prépare la liste des images pour la fenêtre de choix
    images_dispo = [f for f in os.listdir(CHEMIN_IMAGES) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')) 
                    and not f.startswith('seg_')]

    # Tri par groupes (ancien exercice)
    resultats_groupes = calculer_clusters(CHEMIN_IMAGES, n_clusters=3)
    
    image_en_cours = None
    image_segmentee = None
    k_utilise = 3 # Valeur par défaut

    if request.method == 'POST':
        image_en_cours = request.form.get('nom_image')
        
        # On récupère le K du curseur
        k_input = request.form.get('n_clusters')
        if k_input:
            k_utilise = int(k_input)
        
        if image_en_cours:
            chemin_complet = os.path.join(CHEMIN_IMAGES, image_en_cours)
            # On lance la segmentation avec le K choisi
            image_segmentee = calculer_clusters_image(chemin_complet, n_clusters=k_utilise)

    return render_template("clusters.html", 
                           groupes=resultats_groupes, 
                           images_dispo=images_dispo, 
                           image_en_cours=image_en_cours,
                           image_segmentee=image_segmentee,
                           k_utilise=k_utilise) # TRÈS IMPORTANT : renvoie le K pour le curseur

if __name__ == '__main__':
    app.run(debug=True, port=5001)