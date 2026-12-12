import gradio as gr
from moteur import charger, probabilites, decider
import config as cf

modele, classes = charger(cf.POIDS, cf.CLASSES)

def reconnaitre(image):
    if image is None:
        return {}
    return decider(probabilites(modele, image), classes)

demo = gr.Interface(
    fn=reconnaitre,
    inputs=gr.Image(type="pil", label="Photo à tester"),
    outputs=gr.Label(num_top_classes=3, label="Personnes les plus probables"),
    title="Qui est cette personne ?",
)

if __name__ == "__main__":
    demo.launch()