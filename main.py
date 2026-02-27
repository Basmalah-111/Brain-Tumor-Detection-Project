import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sys
import numpy as np
import tensorflow as tf
from PyQt5 import QtWidgets, uic
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QFileDialog
from tensorflow.keras.preprocessing import image


class MainApp(QtWidgets.QMainWindow):
    def __init__(self):
        super(MainApp, self).__init__()

        # Load UI
        uic.loadUi(
            "C:/Users/Basmalah Wagdy/OneDrive/Desktop/amit_2/amit-ai-test/Source/CNN/final_project/design.ui",
            self
        )

        # Load trained model
        self.model = tf.keras.models.load_model(
            "C:/Users/Basmalah Wagdy/OneDrive/Desktop/amit_2/amit-ai-test/Source/CNN/final_project/models/vgg16_final.h5"
        )

      
        self.class_names = ["glioma", "meningioma", "notumor", "pituitary"]

        # Button connections
        self.Upload_Button.clicked.connect(self.load_image)
        self.Predict_Button.clicked.connect(self.predict_image)

        self.image_path = None

        # Progress bar labels
        self.glioma_bar.setFormat("Glioma: %p%")
        self.meningioma_bar.setFormat("Meningioma: %p%")
        self.notumor_bar.setFormat("No Tumor: %p%")
        self.pituitary_bar.setFormat("Pituitary: %p%")
        

    # -----------------------------
    # Load Image
    # -----------------------------
    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Open MRI Image",
            "",
            "Image Files (*.png *.jpg *.jpeg)"
        )

        if file_name:
            self.image_path = file_name
            pixmap = QPixmap(file_name)
            self.Image_label.setPixmap(
                pixmap.scaled(
                    self.Image_label.width(),
                    self.Image_label.height()
                )
            )

    # -----------------------------
    # Predict
    # -----------------------------
    def predict_image(self):

        if self.image_path is None:
            self.result_label.setText("Please upload an MRI image first.")
            return

        # Load image 
        img = image.load_img(
            self.image_path,
            target_size=(224, 224),
            color_mode="rgb"
        )

        img_array = image.img_to_array(img)

        img_array = img_array / 255.0

        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = self.model.predict(img_array, verbose=0)[0]

        print("Raw prediction:", prediction)

      
        predicted_index = np.argmax(prediction)
        predicted_class = self.class_names[predicted_index]
        confidence = prediction[predicted_index] * 100

        
        self.result_label.setText(
            f"Predicted: {predicted_class.upper()}/nConfidence: {confidence:.2f}%"
        )

        # Convert probabilities to percentages
        probs = prediction * 100

        # Update Progress Bars 
        self.glioma_bar.setValue(int(probs[0]))
        self.meningioma_bar.setValue(int(probs[1]))
        self.notumor_bar.setValue(int(probs[2]))
        self.pituitary_bar.setValue(int(probs[3]))
        

        bars = [
            self.glioma_bar,
            self.meningioma_bar,
            self.notumor_bar,
            self.pituitary_bar,
        ]

        # Reset styles
        for bar in bars:
            bar.setStyleSheet("")

        # Highlight predicted class
        bars[predicted_index].setStyleSheet("""
            QProgressBar::chunk {
                background-color: red;
            }
        """)

        # Clinical Alert Logic
        if predicted_class != "no_tumor" and confidence > 80:
            self.result_label.setText(
                f"Predicted: {predicted_class.upper()}/n"
                f"Confidence: {confidence:.2f}%/n"
                "⚠️ HIGH RISK - Immediate specialist review required"
            )
        elif predicted_class != "no_tumor":
            self.result_label.setText(
                f"Predicted: {predicted_class.upper()}/n"
                f"Confidence: {confidence:.2f}%/n"
                "⚠️ Tumor detected - Further imaging recommended"
            )
        else:
            self.result_label.setText(
                f"Predicted: NO TUMOR/n"
                f"Confidence: {confidence:.2f}%/n"
                "✅ No tumor detected"
            )


# -----------------------------
# Run App
# -----------------------------
app = QtWidgets.QApplication(sys.argv)
window = MainApp()
window.show()
sys.exit(app.exec_())