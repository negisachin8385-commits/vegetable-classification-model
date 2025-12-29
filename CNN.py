import cv2
import glob
import numpy as np
from sklearn.model_selection import train_test_split
import time
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# to save the model we have import below libaries
from keras.models import Model
from tensorflow.keras.models import load_model
import os
import pickle

# load image
image_dataset=[
    "Vegetable Images/train/Bean/*.jpg",
    "Vegetable Images/train/Bitter_Gourd/*.jpg",
    "Vegetable Images/train/Bottle_Gourd/*.jpg",
    "Vegetable Images/train/Brinjal/*.jpg",
    "Vegetable Images/train/Broccoli/*.jpg",
    "Vegetable Images/train/Cabbage/*.jpg",
    "Vegetable Images/train/Capsicum/*.jpg",
    "Vegetable Images/train/Carrot/*.jpg",
    "Vegetable Images/train/Cauliflower/*.jpg",
    "Vegetable Images/train/Cucumber/*.jpg",
    "Vegetable Images/train/Papaya/*.jpg",
    "Vegetable Images/train/Potato/*.jpg",
    "Vegetable Images/train/Pumpkin/*.jpg",
    "Vegetable Images/train/Radish/*.jpg",
    "Vegetable Images/train/Tomato/*.jpg",
    ]

all_images=[]
labels=[]
gray=[]
no_of_images=100

for path in image_dataset:
    image_files= glob.iglob(path) # path (folder path)
    count=0

    for file in image_files:  # single image path
        if count>=no_of_images:
            break

        image=cv2.imread(file)
        #cv2.imshow("img",image)
        #cv2.waitKey(150)
        print(image.shape)

        # create label from folder name
        if "Bean" in path:
            label="Bean"
        elif "Bitter_Gourd" in path:
            label="Bitter_Gourd"
        elif "Bottle_Gourd" in path:
            label="Bottle_Gourd"
        elif "Brinjal" in path:
            label="Brinjal"
        elif "Broccoli" in path:
            label="Broccoli"
        elif "Cabbage" in path:
            label="Cabbage"
        elif "Capsicum" in path:
            label="Capsicum" 
        elif "Carrot" in path:
            label="Carrot"
        elif "Cauliflower" in path:
            label="Cauliflower"
        elif "Cucumber" in path:
            label="Cucmber"
        elif "Papaya" in path:
            label="Papaya"
        elif "Potato" in path:
            label="Potato"
        elif "Pumpkin" in path:
            label="Pumpkin"
        elif "Radish" in path:
            label="Radish" 
        elif "Tomato" in path:
            label="Tomato"
                                                         
         

        image_resized=cv2.resize(image,(200,200)) # smaller size for faster training(224,224)
        all_images.append(image)

    
        gray_image =cv2.cvtColor(image_resized,cv2.COLOR_BGR2GRAY)
        gray.append(gray_image)

        """def add_poisson_noise(gray_image):
            noisy=np.random.poisson(gray_image)
            noisy=np.clip(noisy, 0,255).astype(np.uint8) # 0-255 range of pixels
            return noisy

        possion_noisy=add_poisson_noise(gray_image)
        mean_filtered=cv2.blur(possion_noisy,(5,5))
        cv2.imshow("mean filtered",mean_filtered)
        cv2.waitKey(50)
        gray.append(gray_image)"""


        labels.append(label)
        count=count+1
print("total no of images:",len(all_images))
print("length of labels:",len(labels))
print(labels)  

x=np.array(gray)
y=np.array(labels)

# normalize pixel values (0-255, so that all the values in the form of 0-1)
x=x/255.0
print(x)

# label encoder(deep learning donot take text data so we convert textdata into numeric)
le=LabelEncoder()
y_encoded= le.fit_transform(y)
print(y_encoded)

# numeric values convert in the binary format like 0,1
y_encoded= to_categorical(y_encoded)
print(y_encoded)

# save model
model_path="model1.keras"
if os.path.exists(model_path):
    best_model=load_model(model_path)
    with open("test_data.pkl","rb") as f:
        x_test,y_test=pickle.load(f)
    y_predict=best_model.predict(x_test)
    print(y_predict)

else:        


    # split dataset
    x_train,x_test,y_train,y_test=train_test_split(x,y_encoded, train_size=0.7,random_state=42)
    start_time=time.time()

    with open("train_data.pkl","wb") as f:
        pickle.dump((x_train,y_train),f)

    with open("test_data.pkl","wb") as f:
        pickle.dump((x_test,y_test),f)    

    #create a model steps below
    model=Sequential([
        Conv2D(32,(3,3), activation='relu',input_shape=(200,200,1)),# input layer
        MaxPooling2D(2,2), # 32 is neurons and (3,3-- kernal size) and (2,2 filter size)

        Conv2D(64,(3,3),activation='relu'), # convolutional layer
        MaxPooling2D(2,2), # 64 is neuron 

        Conv2D(128,(3,3),activation='relu'),
        MaxPooling2D(2,2), # 128 is neuron

        #output
        Flatten(),
        Dense(128,activation='relu'),
        Dropout(0.5),
        Dense(15,activation='softmax') # 31 total images in dataset

    ])

    model.compile(optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy'])

    epochs=5 # data kitne bar jayega 

    checkpoint_filepath="model1.keras"
    from tensorflow.keras.callbacks import ModelCheckpoint

    model_checkpoint_callback= ModelCheckpoint(
        filepath=checkpoint_filepath,
        monitor="val_accuracy",
        verbose=1,
        save_best_only=True
    )

    # model training
    model.fit(x_train,y_train,epochs=15,batch_size=32,validation_data=(x_test,y_test),callbacks=[model_checkpoint_callback])
    bestmodel=load_model(checkpoint_filepath)

    predict=bestmodel.predict(x_test)
    print(predict)
    predicts=np.argmax(predict)
    print(predict)

    
    #model testing
    test_loss,test_acc=model.evaluate(x_test,y_test)
    print("test loss",test_loss)
    print("test_acc",test_acc*100)