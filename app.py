from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

app = Flask(__name__)

model_simple = load_model("models/model_simple.h5")
model_cnn = load_model("models/model_cnn.h5")

def prepare_image(image):
    image = image.convert("L")        
    image = image.resize((28, 28))    
    image = np.array(image) / 255.0
    return image

@app.route("/", methods=["GET", "POST"])
def index():
    result_simple = None
    result_cnn = None

    if request.method == "POST":
        file = request.files.get("image")
        if file:
            img = Image.open(file)

            img_simple = prepare_image(img).reshape(1, 28, 28)
            img_cnn = prepare_image(img).reshape(1, 28, 28, 1)

            pred_simple = model_simple.predict(img_simple)
            pred_cnn = model_cnn.predict(img_cnn)

            result_simple = int(np.argmax(pred_simple))
            result_cnn = int(np.argmax(pred_cnn))

    return render_template(
        "index.html",
        result_simple=result_simple,
        result_cnn=result_cnn
    )

if __name__ == "__main__":
    app.run(debug=True, port=5000)