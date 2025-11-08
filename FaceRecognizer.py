import cv2 as cv
import numpy as np
import os

class FaceRecognizer():
    def __init__(self) -> None:
        self._FaceRecognizer = "C:\\Users\\mrbak\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\cv2\\data\\haarcascade_frontalface_default.xml"
        self.FaceCascade = cv.CascadeClassifier(self._FaceRecognizer)   
    @property
    def FaceRecognizer(self):
        return self._FaceRecognizer
    
    def FaceDetect(self, imgGray):
        Faces = self.FaceCascade.detectMultiScale(imgGray, 1.1, 5, minSize=(80,80))
        return Faces
    
    def load_faces(self, folder):
        faces, ID, names = [], [], []
        
        for idx, filename in enumerate(os.listdir(folder)):
            img_path = os.path.join(folder, filename)
            img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
            if img is None:
                continue
            face_found = self.FaceCascade.detectMultiScale(img, 1.1, 5)
            img = cv.resize(img, (200,200))
            
            if len(face_found) > 0:
                (x, y, w, h) = face_found[0]
                img = img[y:y+h, x:x+w]
                faces.append(img)
                ID.append(idx)
                face_name = os.path.splitext(filename)[0]
                names.append(face_name)
                
        return faces, np.array(ID), names

    def train_model(self, folder):
        faces, labels, names = self.load_faces(folder)
        if not faces:
            raise ValueError("No faces found in the dataset")
        
        recognizer = cv.face.LBPHFaceRecognizer()
        recognizer.train(faces, labels)
        
        return recognizer, names
    
    def scan_face(self, folder, confidence_lvl = 80):
        Green, White = (0,255,0), (255,255,255)
        recognizer, names = self.train_model(folder)
          
        cam = cv.VideoCapture(0)
          
        while True:
            flag, img = cam.read()
            if not flag:
                return
            imgGray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            imgGray = cv.equalizeHist(imgGray)
            imgGray = cv.convertScaleAbs(imgGray, alpha=1.2, beta=20)
              
            faces = self.FaceDetect(imgGray)
            
            for (x, y, w, h) in faces:
                face_roi = imgGray[y:y+h, x:x+w]
                face_roi = cv.resize(face_roi, (200,200))
                
                ID, confidence = recognizer.predict(face_roi)
                
                if confidence < confidence_lvl:
                    name = names[ID]
                    cv.rectangle(img, (x,y), (x+w, y+h), Green, 1)
                    cv.putText(img, f"Face {ID}: {name} ({confidence:.1f})", (x, y+h+20), cv.FONT_HERSHEY_COMPLEX, 0.7, White, 1)
            
            cv.imshow("LBPH Face Recognition", img)

            if cv.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
                break
            
folder = "C:\\Users\\mrbak\\Pictures\\Images"      
Face = FaceRecognizer()

Face.train_model(folder)
Face.scan_face(folder)