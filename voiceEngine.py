import speech_recognition as sr
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import mysql.connector
import os
import pygame

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(96, 96, 1)))
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(1024, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(6, activation='softmax'))
model.load_weights('model/new_model_CNN_100.h5')

# Initialize the voice recognizer
recognizer = sr.Recognizer()

# Connect to MySQL database
mydb = mysql.connector.connect(host="localhost", user="root", passwd="root", database="gestureapp")
mycursor = mydb.cursor()

# Initialize pygame for animation
pygame.init()
clock = pygame.time.Clock()
display_width = 400
display_height = 300
game_display = pygame.display.set_mode((display_width, display_height))
pygame.display.set_caption('Voice Command Animation')

# Colors
white = (255, 255, 255)
blue = (0, 0, 255)
red = (255, 0, 0)

# Font
font = pygame.font.SysFont(None, 30)

# Function to display animation
def display_animation(command_text, recognized):
    game_display.fill(white)
    circle_radius = 100  # Fixed circle radius
    if recognized:
        pygame.draw.circle(game_display, red, (display_width // 2, display_height // 2), circle_radius, 2)  # Red border
    else:
        pygame.draw.circle(game_display, blue, (display_width // 2, display_height // 2), circle_radius, 2)  # Blue border
    if command_text:
        text = font.render(command_text, True, blue)
        text_rect = text.get_rect(center=(display_width // 2, display_height // 2))
        game_display.blit(text, text_rect)
    pygame.display.update()

# Dictionary which assigns each label an emotion (alphabetical order)
gesture_dict = {0: "back", 1: "blank", 2: "buy", 3: "more", 4: "next", 5: "previous"}

# Voice commands associated with each gesture
gesture_voice_commands = {
    "back": ["go back" ],
    "blank": ["nothing"],
    "buy": [ "buy"  ],
    "more": ["more"],
    "next": ["next"],
    "previous": ["previous"]
}

while True:
    # Voice recognition
    with sr.Microphone() as source:
        print("Listening for voice command...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        command = recognizer.recognize_google(audio).lower()
        print("Voice command:", command)

        # Match voice command with gesture
        matched_gesture = None
        for gesture, voice_commands in gesture_voice_commands.items():
            if command in voice_commands:
                matched_gesture = gesture
                break

        if matched_gesture is not None:
            if matched_gesture in gesture_dict.values():
                print("Voice command matched with gesture:", matched_gesture)
                # Perform action based on the matched gesture
                # For example, update the database
                gid1 = "1"
                sql = "UPDATE gestureinfo SET gesturename=%s WHERE gid=%s"
                val = (matched_gesture, gid1)
                mycursor.execute(sql, val)
                mydb.commit()
                print(mycursor.rowcount, "record updated.")

            # Display command text in the circle
            display_animation(command, recognized=True)
            pygame.time.delay(2000)  # Display command for 2 seconds after recognition
            display_animation("", recognized=False)  # Clear animation

    except sr.UnknownValueError:
        print("Could not understand audio.")
    except sr.RequestError as e:
        print("Could not request results from Google Speech Recognition service; {0}".format(e))

    # Handle events to close the animation window
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            quit()

    clock.tick(60)
