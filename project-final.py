"""
EHB 420E - Artificial Neural Networks
Project: DNN based Intrusion Detection System
CRN:22233
Students Name           Number
İlayda Nur Çokçalışkan  040190054
Serdar Yaşar            040190077
Lina Yılmaz             040210929
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tkinter
import tensorflow as tf
from tkinter import messagebox, Tk, Label, Button, Text, Scrollbar, END, W, CENTER
from tkinter.filedialog import askopenfilename
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# Creating main Tkinter window
main = Tk()
main.title("EHB 420E - Deep Learning Project ")
main.geometry("1500x700")

# Declare global variables for use throughout the program
global file
global labels
global columns
global balanced_data
global data
global x, y, x_train, x_test, y_train, y_test
global dnn_acc

# Defining a class for logging training progress in the text widget
class TextLogger(Callback):
    def __init__(self, text):
        self.text_widget = text

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        # Inserting log messages into the text widget after each epoch step
        self.text_widget.insert(END, f"Epoch {epoch + 1} - loss: {logs['loss']:.4f} - accuracy: {logs['accuracy']:.4f} - test_loss: {logs['val_loss']:.4f} - test_accuracy: {logs['val_accuracy']:.4f}\n")
        self.text_widget.see(END)

# Checking if a value can be converted to float used for preprocessing stage
def isfloat(value):
    try:
        float(value)
        return True
    except ValueError:
        return False

# Function for uploading the dataset
def upload():
    global file
    text.delete('1.0', END)
    file = askopenfilename(initialdir="dataset")
    pathlabel.config(text=file)
    text.insert(END, "Dataset loaded\n\n")

# Function for importing data
def import_data():
    global balanced_data
    balanced_data = pd.read_csv("clean.txt")     # Reading the file and assigning it
    return balanced_data

# Function for splitting the data set into train and test sets
def split_dataset(balanced_data):
    x = balanced_data.values[:, 0:38]    # Extracting columns 0 to 37 as features from the given dataset
    y = balanced_data.values[:, 38]      # Extracting labels (column 38) from the given dataset

    y = y.astype(int)       # Ensuring labels are integers

    scaler = StandardScaler()
    x = scaler.fit_transform(x)          # Initializing the standard scaler for feature scaling
    # Splitting the dataset into training and testing sets with 80% training data and 20% testing data
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
    # Converting the training labels to one-hot encoded format with 23 classes
    y_train = to_categorical(y_train, num_classes=23)
    # Converting the testing labels to one-hot encoded format with 23 classes
    y_test = to_categorical(y_test, num_classes=23)
    return x, y, x_train, x_test, y_train, y_test

# Function for preprocessing the dataset
def preprocess():
    global labels
    global columns
    global file

    # Clearing text widget
    text.delete('1.0', END)

    # Defining column names and labels for the given dataset
    columns = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment",
               "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted",
               "num_root", "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
               "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
               "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
               "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
               "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
               "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label"]

    # Defining labels for the given data
    labels = {
        "normal": 0, "neptune": 1, "satan": 2, "ipsweep": 3, "portsweep": 4, "smurf": 5, "nmap": 6,
        "back": 7, "teardrop": 8, "warezclient": 9, "pod": 10, "guess_passwd": 11, "buffer_overflow": 12,
        "warezmaster": 13, "land": 14, "imap": 15, "rootkit": 16, "loadmodule": 17, "ftp_write": 18,
        "multihop": 19, "phf": 20, "perl": 21, "spy": 22
    }

    balanced_data = pd.read_csv(file)           # Reading the dataset and assigning it
    dataset = ''                                # Initializing an empty string for storing data
    index = 0                                   # Initializing an index for tracking the row number
    cols = ''                                   # Initializing an empty string for storing the column names

    # Iterating over each row in the training data
    for index, row in balanced_data.iterrows():
        # Iterating over the 41 columns (features) of the row
        for i in range(0, 41):
            if isfloat(row.iloc[i]):                # Checking if the value is numeric
                dataset += str(row.iloc[i]) + ','   # Appending the numeric value to the dataset string
                if index == 0:                      # Checking if it's first row
                    cols += columns[i] + ','        # Building string of column names
        dataset += str(labels.get(row.iloc[41]))    # Appending the label (numeric value) to the dataset string
        if index == 0:                              # Checking if it's first row
            cols += 'Label'                         # Adding the 'Label' column name
        dataset += '\n'                             # Adding a newline character for separating rows
        index = 1                                   # Skipping the column name building for subsequent rows

    # Writing the cleaned test data and column names to a new file
    f = open("clean.txt", "w")
    f.write(cols + "\n" + dataset)
    f.close()

    text.insert(END, "Removed non numeric characters from dataset and saved inside clean.txt file\n\n")
    text.insert(END, "Dataset Information\n\n")
    text.insert(END, dataset + "\n\n")

# Function for generating the model
def generate_model():
    global data
    global x, y, x_train, x_test, y_train, y_test

    data = import_data()                                           # Importing the dataset
    x, y, x_train, x_test, y_train, y_test = split_dataset(data)   # Splitting the dataset into train and test sets
    text.delete('1.0', END)                                # Clearing any existing content in the text widget
    text.insert(END, "Training model generated\n\n")

# Function for running the Deep Neural Network
def run_dnn():
    global dnn_acc
    global x, y, x_train, x_test, y_train, y_test
    text.delete('1.0', END)                     # Clearing any existing content in the text widget

    try:
        model = Sequential()
        model.add(Dense(64, input_dim=x_train.shape[1], activation='relu')) # Defining input shape
        model.add(Dropout(0.2))     # Adding dropout layer to prevent overfitting
        model.add(Dense(32, activation='relu'))
        model.add(Dropout(0.2))     # Adding another dropout layer to prevent overfitting
        model.add(Dense(23, activation='softmax'))  # Output layer with softmax activation

        # Using Adam optimizer with 0.001 learning rate
        optimizer = Adam(learning_rate=0.001)

        # Compiling the model with categorical crossentropy loss and accuracy metric
        model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

        text_logger = TextLogger(text)

        # Training the model with given parameters
        history = model.fit(x_train, y_train, epochs=15, batch_size=32, verbose=0, validation_data=(x_test, y_test), callbacks=[text_logger])

        # Printing results
        text.insert(END, "Prediction Results\n\n")
        prediction_data = prediction(x_test, model)
        dnn_acc = cal_accuracy(y_test, prediction_data, 'DNN Accuracy')
        messagebox.showinfo("Your accuracy", "DNN Accuracy = " + str(dnn_acc))

        # Plotting for Accuracy
        plt.figure(figsize=(10, 5))
        plt.plot(history.history['accuracy'])
        plt.plot(history.history['val_accuracy'])
        plt.title('Model accuracy')
        plt.ylabel('Accuracy')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Test'], loc='upper left')
        plt.show()

        # Plotting for Loss
        plt.figure(figsize=(10, 5))
        plt.plot(history.history['loss'])
        plt.plot(history.history['val_loss'])
        plt.title('Model loss')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Test'], loc='upper left')
        plt.show()

    except Exception as e:
        text.insert(END, f"Error: {str(e)}\n")

# Function for prediction
def prediction(x_test, cls):
    y_pred = cls.predict(x_test)        # Using the trained model to predict the output for the test data
    y_pred = np.argmax(y_pred, axis=1)  # Converting the predicted probabilities to class labels
    return y_pred                       # Returning the array of predicted class labels

# Function for calculating accuracy and other performance metrics
def cal_accuracy(y_test, y_pred, details):
    # Converting one-hot encoded true labels to class labels
    y_test_labels = np.argmax(y_test, axis=1)
    # Computing the confusion matrix for true and predicted labels
    cm = confusion_matrix(y_test_labels, y_pred, labels=np.arange(23))
    # Calculating the accuracy
    accuracy = accuracy_score(y_test_labels, y_pred) * 100
    text.insert(END, details + "\n\n")

    text.insert(END, "Accuracy : " + str(accuracy) + "\n\n")
    # Adding the classification report to the text widget, specifying zero-division for handling division by zero
    text.insert(END, "Report : " + str(
        classification_report(y_test_labels, y_pred, zero_division=1, labels=np.arange(23),
                              target_names=list(labels.keys()))) + "\n")
    # Adding the confusion matrix to the text widget
    text.insert(END, "Confusion Matrix : \n" + str(cm) + "\n\n\n\n\n")

    # Plotting the confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=list(labels.keys()), yticklabels=list(labels.keys()))
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

    return accuracy

# Setting up the GUI layout
font = ('Courier New', 18, 'bold')
title = Label(main, text='Intrusion Detection System using DNN', anchor=W, justify=CENTER)
title.config(bg='#E8DFCA', fg='#1A4D2E')
title.config(font=font)
title.config(height=2, width=39)
title.place(x=30, y=5)

font1 = ('Courier New', 12, 'bold')

# Button for user to upload the Dataset
uploadButton = Button(main, text="Upload NSL-KDD Dataset", command=upload, bg='#1A4D2E', fg='#F5EFE6', bd=2)
uploadButton.place(x=38, y=100)
uploadButton.config(font=font1)

pathlabel = Label(main)
pathlabel.config(bg='#E8DFCA', fg='#322C2B')
pathlabel.config(font=font1)
pathlabel.place(x=38, y=135)

# Button for user to Preprocess the Dataset
preprocessButton = Button(main, text="Preprocess Dataset", command=preprocess, bg='#1A4D2E', fg='#F5EFE6', bd=2)
preprocessButton.place(x=38, y=170)
preprocessButton.config(font=font1)

# Button for user to Generate Training Model
modelButton = Button(main, text="Generate Training Model", command=generate_model, bg='#1A4D2E', fg='#F5EFE6', bd=2)
modelButton.place(x=38, y=240)
modelButton.config(font=font1)

# Button for user to Run the Deep Neural Network Model
dnnButton = Button(main, text="Run DNN Algorithm", command=run_dnn, bg='#1A4D2E', fg='#F5EFE6', bd=2)
dnnButton.place(x=38, y=310)
dnnButton.config(font=font1)

# Creating a text widget for displaying the output
font1 = ('Courier New', 10, 'bold')
text = Text(main, height=30, width=100)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=600, y=100)
text.config(font=font1)

# Setting the background color of the main window
main.config(bg='#E8DFCA')

# Starting the Tkinter main loop
main.mainloop()