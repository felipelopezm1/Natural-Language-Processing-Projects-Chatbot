# Misc
import os
from pyexpat import model
import random as random
from random import shuffle
from datetime import datetime
import re

# Import ChatbotBase class
from chatbot_base import ChatbotBase

# ML stuff
from datasets import load_dataset
from sklearn.preprocessing import LabelEncoder
from setfit import SetFitModel, SetFitTrainer
from sentence_transformers.losses import CosineSimilarityLoss

# Surpress PyTorch warning messages bein printed to terminal
import warnings 
warnings.filterwarnings("ignore")

class MyChatbot(ChatbotBase):
    def __init__(self, name="Devils ID"):
        ChatbotBase.__init__(self,name)
        
        # Load in trained model
        self.model = SetFitModel.from_pretrained("ckpt/", local_files_only=True)


    # Clean and process input text
    def process_input(self, user_input):
        processed_input = re.sub(r'[^\x00-\x7f]',r'', user_input) 
        processed_input = processed_input.lower()
        return processed_input
    
    # Respond to Greeting intent
    def greeting(self):
        print(f'Welcome to the {self.name} Office 202')
    
    # Respond to Farewell intent
    def farewell(self):
        self.conversation_is_active = False
        responses = ['Goodbye',
                    'Have a nice day',
                    'See you later!',
                    'Take care, bye!']           
        
        print(random.choice(responses))
        return self.farewell

    # Respond to Positive Confirmation intent
    def respond_postive_confirmation(self):
        responses = ['Great!',
                    'Happy to be of service!',
                    'Glad I could help.',
                    'no problem.']           
        
        print(random.choice(responses))
        return self.respond_postive_confirmation


    # Respond to Negative Confirmation
    def respond_negative_confirmation(self):
        responses = ["You know, i don't get paid enough for this, just to go to\nthat queue over there and say what you want",
                    'come on both you and I dont want to be here forever, just go there and wait',
                    "I am getting tired of this conversation",
                    'Im calling the manager over']           
        
        selected_response = random.choice(responses)
        print(selected_response)
        return selected_response 
        

    # Respond to Small Talk intent
    def respond_small_talk(self):
        responses = ['I am good, how are you?',
                    "I'm doing great!",
                    "All good thanks for asking, how are you?",
                    "I'm doing fine, how has your day been?"]           
        
        print(random.choice(responses))
        return self.respond_small_talk

    def manager(self):
        
        responses = ['Hey! Max here',
                    "Heya, devil of time here",
                    "Wont even try, dead.",
                    "Please follow this other line"]           
        input("[Press Enter to standup...]")
        print("(You notice a weird table, with 3 buttons, what do you do?)")
        text = input("Type 1, 2 or 3")  # or raw_input in python2
        if text == "1":
            print("(you feel like yup you screwed up)")
            self.lose_1()
        elif text == "2":
            self.lose_1()
        elif text == "3":
            print("-Calling Mr M Anager!-")
            self.outcome_3()
        else:
            print("(you leave without pressing anything)")
            selected_response = random.choice(responses)
            print(selected_response)  # Print the randomly chosen response
            # Check the selected response
            if selected_response == 'Hey! Max here':
                self.outcome_1()
            elif selected_response == 'Heya, devil of time here':
                self.outcome_2()
            elif selected_response == 'Please follow this other line':
                self.outcome_3()
            elif selected_response == 'Wont even try, dead.':
                self.farewell()
            return self.manager
            
    def outcome_1(self):
        print("Vice President Woof")
        print("Hey There maybe dead fellow! wait a second this may be a mistake")
        print("""\                                                     
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒▒▓▓▓▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓██████▓▒█▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓████████▓▒▒▒▒░░░░▓░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░▓███████████▓░░░▒▓▓▒▒▓▒░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░▒███████████▓▒▒░░░░████▒▒░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░▒███████████░░░▓░░░░▓██▒░█▓░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░▓███▓█▓▓███▓▒▓▒░░░░▒▓██░░▒███░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░▒▓██▓▒░░░░██▓▒▒▒█▓▓▓▓█████░▒█████▒░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▒▓███▓▒░░░░░░▒██▒░░▒▓█▒▓▓████▓░░▒█████▓░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▒▒░░░░░░░░░░░▓█░░░░░▓▓▓▒▒▒▒▓▓░░░░░▒▒░▒██▓▒░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░▒░▓▓░░░░░░▒▓▒░░░░░░░░░░░░░░▒████▓░░░░░░░░░░░░
        ░░░░▓▓▒▒▒▒░░░░░░░░░░░▒▓██░░░░░░░░░░░░▒▒▒▒░░░░░░░░░░░░▒█████▓░░░░░░░░░░
        ░░░▓█████████▓▓▓▒▒▒▓██▓▒░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░▒▓████▒░░░░░░░░
        ░░▒█████████▓▓▓██████▒░░░░░░░░░▓▒░░░▒░░░▒░░░░░░░░░░░░░░░░░░░▒▓░░░░░░░░
        ░░▓████████████████▓░░░░░░░░░░▒▓▓▓▓░▓▒░░▒▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░████████████████▓▒░░░░░░░░░░░░░░▒░▒░░░░░░▓░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░███████████████▒░░░░░░░░░░░░░░░░▒▒▓░░░░░░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░
        ▓██████████████▒▒░░░░░░░░░░░░░░░░░▒▒░░░░░░░▒▒░░▒░░░░░░░░░░░░░░░░░░░░░░
        ██████████████▓▒░░░░░░░░░░░░░░░░░░▓▓░▒░░░░░░▒░░░░░░░░░▒░░░░░░░░░░░░░░░
        █████████████▒▒▒░░░░░░░░░░░░░░░░░░░░░▒▓▒░░░░░▓░░░░░▒▒█▒░░░░░░░░░░░░░░░
        ████████████▓▒░░░░░░░░░░░░░░░░░░░░░░▒▒░▒░░░░░░▒░░░░▓███░░░░░░░░░░░░░░▒
        ████████████▓▓▒▒░░░░░░░░░░░░░░░░░░░░░▒▒▓▒░░░░░▒░░░░████░░░░░░░░░░░▒▓▒▒
        ████████████▓▓▒▒▒░░░░░░░░░░░░░░░░░░░░░▒▒▓▓░░░░░▒░░░████░░░░░░░░░░░▒▒▒▒
        ███████████▓▒▒▒░░░░░░░░░░░░░░░░░░░░░░░░░▓▓▓░▒▒░▓░░▒▓██▓░░░░░░░░░░░░▒░░
        ███████████▓░░▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒██▒▓▓▓▒▒█▓▓░░░░░░░░░░░░▒▒▒
        ██████████▓▓░░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░▒█▓▒▓▒▒▓▓░▓█▒░░░░░░░░░░░▒▒▒░
        ███████████▓▒░▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒▒░██▓▓▒▒▓█▓▓░░░░▒░░░░░░
        ███████████▓▓▒▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓█░██▓███▒░░▓▒▒▒░░░░░░░░
        █████████████▓▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓░▒▓██▒▒▓▓▓█▒░░░░░░░░░
        ██████████████▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒██▒▒██▒░░░░░░░░░░░░▒▒▒
        ███████▓███████▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒████▓██░░░░░░░░░▒▓▓▓▒▒
        ████████████████▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░█████▓░▒▒▒▒▒░░░▒▒▓██▒░
        █████████████████▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓███████████░░░░▒▓█▓▒▒
        ████████████████▓▒░░░░░░░▒▒▒▒▒▓▓▓▓▓▓▓▓▒▒░▒▒▒░░░░░░██████████▒▒▒▒▒▓█▒░░
        ████████████████▒░░░▒▓█████████████▓▓█▓▓▓▓▓▒▒▓▒░▒▒███████████▒░░░▓█░░░
        ██████████▓▓█████▓▓████████████████▓▓██████▓▓█▓▒▒▒███████████▒░▒███░░░
        ████████▒░░░▒▓████████████████████████████████▓▓▓██████████████████░░░
        ██████▓░░░░░░░░▒▒▒▓███████████████▓▓▓▓███████████████████████████████▓
        ▓████▓▒▒▓░░░░░░░░░░░▒▓██████████████████████████████▓█████████████████
        ░▓███▒░▓▓▓░░░░░░░░▒▓▒▒▒▒▓████████████████████████████▓████████████████
        ░░▒██▓░░░░░▒░░░░░▓█████▓▓█████████████████████████████████████████████
        ░░░░░░░░░░░░▒░░▒███████████▓▓▓▓▓██████████████████████████████████████
        ░░░░░░░░░░░░░░░▓██████████▓▓▓▓███████▓██████▓▓████████████████████████
        ░░░░░░░░░░░░░░▒██████████▓▓▓▓▓████▓▓▓▓▓▓▓▓▓▓▓███▓▓▓███████████████████
        ░░░░░░░░░░░░░░░█████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓██▓▓██████████████████████
                    """)
        class_label_map = {
        0: "Greeting", #Will trigger ask again 
        1: "Farewell", #Will trigger ask again
        2: "Positive Confirmation", #Will activate Path 0 (Game Over) readyyyyy
        3: "Negative Confirmation", #(Dont give name) Will activate Path 2 readyyyy
        4: "Small Talk", #(Small Talk) Will activate Path 2 readyyy
        5: "Time Enquiry", #(Small Talk) Will activate Path 2 readyyy
        6: "Help", #(Ask Question) Will activate Path 1 r
        7: "Escalation to Human", #(Ask Question) Will activate Path 1 r
        8: "Request Joke", #(Act Weird) Will activate Path 2.1 or Path 2
        9: "Random Nonsense" #(Act Weird) Will activate Path 2.1 or Path 2
        }
        
        input_text = input("I need you to sign here with approval from your side: (as Yes I do)\n")
        model = SetFitModel.from_pretrained("ckpt/", local_files_only=True)
        output_probs = model.predict_proba(input_text)
        output_probs = output_probs.tolist()
        #print(f'list of class probabilities: {output_probs}')

        max_conf = max(output_probs)
        max_class = output_probs.index(max_conf)
        confidence_lvl = 0.3
        if class_label_map[max_class] == "Positive Confirmation" and max_conf > confidence_lvl:
            print("Got it, wait here, you will se mr M Anager soon")
            self.outcome_3()
            
        elif class_label_map[max_class] == "Random Nonsense" and max_conf > confidence_lvl:
            print("what?")
            self.outcome_4()

        else:
            print("welp bad luck, lets see if someone can check on you even without your name")
            input("check over there and see if there is someone [press enter to check]\n")
            coin_toss = ['heads',"tails"]           
            coin_toss_result = random.choice(coin_toss)
            #print(coin_toss_result)  # Print the randomly chosen response
            # Check the selected response
            if coin_toss_result == 'heads':
                input("you see an exit and just ran to it [press enter to check]\n")
                self.lose_1()
            elif coin_toss_result == 'tails':
                self.outcome_2()

        return self.outcome_1

        
    def outcome_2(self):
        print("Manager Orca")
        print("Hey, im going to check the system, but I dont promise anything")
        print("""\                                                     
        █▓▓███▓▓▓▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░▒░▓██▓▓▒▒▒░░░░░░░░░░░░░░░░░░░░░▒▓░░░░░░░░░░░░░
        █▓▓▓▓▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▓▓██▓▓▓██░░░░░░░░░░░░░░░░░░░░░▓▓░░░░░░░░░░░░░
        ▓▒▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▓███▓░░░░░░░░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░
        ▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒░▒▒░░░░░▒▒▓░░░░░░░░░░░░░░▒░░░░░░░▒▒░░░░░░░░░░▒▒▒
        ▒░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒▓▓▒▓▒▒░▒░▒██▓▒░░░░░░░░░░░░░▓▒░░░░░░▒▓▒░░▒▒▓▓███████
        ▒░░░░░░░░░░░░░░░░░░░░░░░░▒▓▒▓▓▓▒▒░░▒░▒█▓▓▒░░░░░░░░░░░░░░░▒▒▒▓▓▓██▓▒▒▓▓█████▓████
        ░░░░░░░░░░░░░░░░░░░░░░░▓▓▒▓▓█▓▓░░▒▒░░▒▓▓▒░░░░░░░░░░░░░░░░▒▓▓▓▓▓███▒▓▓▓███▓▓█████
        ░░░░░░░░░░░░░░░░░░░░░▒██▓▓▓▓▓▓▒░▒▒▒▒░░▒░░░░░░░░░░░░░░░░░░▒▓▓▓▓▓██████▓▓▓▓▒▒▒░░░░
        ░░░░░░░░░░░░░░░░░░▒▒▓██▓█▓▓▓▓▓▒▒▒▒▓░░░░░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒▒█▓▒░░░▒▓▓░░░░░░░
        ░░░░░░░░░░░░░░░░░▓▓░██▓▓▓█▓▓▒▒▒█▓▒▒░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░█▓▓░▒▓▓▓░░░░░░░░
        ░░░░░░░░░░░░▒▒▓███░░██▓▓██▓▓▓▓▓██▓▒░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░█▒▒▒██▓░░░░░░░░░
        ░░░░░░░░░▒▓███████░░▓█▓▓██▓█▓▓███▓▒░░░░░▒▒░░░░░░░░░░░░░░░░░░░░░▒░░▒▓█▓░░░░░░░░░░
        ░░░░░░▒███████████░░▒█▓██████████▓▒▒░░░░▒▓█▒▒░░░░░░░░░░░░░░░░▒▒░▒▒▓█▒░░░░░░░░░░░
        ▓▓▓███████████████░░░████████████▓▒░░▒░▒▒▓▒▓▒░░░░░░░░░░░░░░░░░░░▒█▓░░░░░░░░░░░░░
        ██████████████████░░░▓███████████▓▒░░░▒▒▒░░░░░░░░░░░░░░░░░░░░░▒▓▓▓▒░░░░░░░░░░░░░
        ░▓████████████████░░░░████████████▓▒░░░░░░░░░░░░░░░░░░░░░░░░▒▒░▒█▒░░░░░░░░░░░░░░
        ▓░░▓██████████████▒░░░▒█████████████▓▒░▒▒▒░░░░░░░▒░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░
        ██▓███████████████▒░░░░▒█████████████▓▒▒██▓▒▒▒░░▒▒▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ███████████████████░░░░░░▓████████████▓▓▓▓▓▓▓▒▒▒▒▓▓▓█▓▓▓▒░░░░░░░░░░░░░░░░░░░░░░░
        ███████████████████▒░░░░░░░▓██████████████████▓▒▓▒▓▓███▓░░░░░░░░░▒░░░░░░░░░░░░░░
        ████████████████████▒░░░░░░░░▓███████████████████▓████▓░░░░░░░░░░░░░░░░░░░░░░░░░
        ███████████████████▓▓░░░░░░░░▒▒▓█████████████████████▒░░░░░░▒▒░░░░░░░░░░░░░░░░░░
        ████████████████████▒░░░░░░░░██▒▓██████████▓▓█████▓▒░░░▒▒░░░░░░▒░░░░░░░░░░░░░░░░
        ███████████████████▓░░░░░░░░▓███▓▒▓██████▓▒░░▒████████▓▓░░░░░░░▓▒░░░░░░░░░░░░░░░
        ███████████████████▓░░░░░░░░▒▒▓███████████▓▒░░▒█████████▓▓▒▒▒█▓░░░░░░░░▒▒░░░░░░░
        ████████████████████░░░░░░░░░░░░▒█████████▒▒░░░▓███████████████▓▒░▒▓█▒░░▓▓░░░░░░
        ████████████████████░░░░░░░░░░░░░░▓██████░░░░░░░░▒▓█████████████████▓▓░░▒░▒░░░░░
        ░▒██████████████████▒░░░░░░░░░░░░░░██████░░░░░░░░▒░▓███████████████▓▓▓░░░░▓░░░░░
        ░░░░▒▓██████████████▓░░░░░░░░░░░░░░░█████▒░░░░░░░░░░▒▒▓▓██████████████▓▒▒▒█░░░░░
        ░░░░░░░░█████████████░░░░░░░░░░░░░░░██████░░░░░░░░░░░▒░░░░▓▓██████████████▒░░░░░
        ░░░░░░░░░▓███████████▒░░░░░░░░░░░░░░██████▒░░░░░░░░░░░▒░▒██░▓▓█▓█████████▓░░░░▒░
        ░░░░░░░░░░███████████▓░░░░░░░░░░░░░░███▓█▒░░░░░░░░░░░░░▓██▓▓██▓█▓██████▒░░░░░░▓█
        ░░░░░░░░░▒▓██████████▓░░░░░░░░░░░░░░█▓░░░░░░░░░░░░░░░░░░▓███▓▒▒▒▓▓▒▒▒▒░░░░░░░░██
        ░░░░░░░░░▒▒▒▓████████▒░░░░░░░░░░░░░░░█▒░░░░░░░░░░░░░░░░░░▓████▒░░░░░░░░░░░░░▒███
        ░░░░░░░░░░▒▓█████████░░░░░░░░░░░░░░░░░▓░░░░░░░░░░░░░░░░░░░█████▓░░░░░░░░░░▒█████
        ░░░░░░▒▒▒▒░▒▒▒▒▒▒▒▓██░░░░░░░░░░░░░░░░░░▓░░░░▒▓█▓░░░░░░░░░░░█████▓▒░░░░░▒▓███████
        ░░░░░░░▒▓▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓█▓▓███▓░░░░░░░░░░░▓██████▓▓████████████
        ░░░░░░░▒▓░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░████████░░░░░░░░░░░█████████████████████
        ░░░░░░▒▓█▒░░░░░░░░░░▒▓██░░░░░░░░░░░░░░░░███████▓░░░░░░░░░░▓█████████████████████
        ███████▒▓██▓▓▓▓▓▒▒▓▒▓▓▒▓█▒░░░░░░░░░░░░░▒███████▓░░░░░░░░▒▓██████████████████████
        ████▒▒▓▓▓▓█▓▓▓▓██▒░▒░░░░▓██▓▒▒░░░▒▒▒▒░░░███████▓░░░░░░▒▓████████████████████████
        ███▓▒░▒█▓▓██████░░░░░░░░░▓██████░░░░░░░░███████▓▒▒░░░▒▒▓████████████████████████
        ████████████▓▓▒░░░░░░░░░░░░▒▒▒▓█▓░░░░░░▓████▒▒▓█░░░░▒▒▓█████████████████████████
        ███████████▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓███████▒░▒▒▓▓▓██████▒▒█████████████████
        ██████████▓▓█▓▓▓▓██▒▒░░░░░░░░░░░░░░░░░░░▓███████▓▒▒▒▒▓██████▓░░▒▓███████████████
        ████████████████████▓▒░░░░░░░░░░░░░░░░░░░▒██████▓▓▓▓▓▓██████░░░░░░░▓████████████
        ████████████████████████▓▓▓▓████████████████████▒▒▒▓▓██████▓░░░░░░░░░░▓█████████
        █████████████████████████████████████████████████▓▒▓▓██████▓░░░░░░░░░░░░▒▓▓▓▒░░░
        █████████████████████████████████████████████████▒░░▒███████░░░░░░░░░░░░░░░░░░░░
        ███████████████████████████████████████████████░░░░░░░░░░▒▒▓███▓▒▒▒░░░░░░░░░░░░░
        ███████████████████████████████████████████████▓▒░░░░░░░░░░░▒██████████▓▓▒▒░░░░░
        ▓▓██████████████████████████████████████████████▓▓▒░░░░░░░░░░░░░▒▓█████████████▓
        █▓▓████████████████████████████████████████████████▒░░░░░░▒▒▓▓▓▓▓▒▒░▒▒▓█████████
                    """)
        
        class_label_map = {
        0: "Greeting", #Will trigger ask again 
        1: "Farewell", #Will trigger ask again
        2: "Positive Confirmation", #Will activate Path 0 (Game Over) readyyyyy
        3: "Negative Confirmation", #(Dont give name) Will activate Path 2 readyyyy
        4: "Small Talk", #(Small Talk) Will activate Path 2 readyyy
        5: "Time Enquiry", #(Small Talk) Will activate Path 2 readyyy
        6: "Help", #(Ask Question) Will activate Path 1 r
        7: "Escalation to Human", #(Ask Question) Will activate Path 1 r
        8: "Request Joke", #(Act Weird) Will activate Path 2.1 or Path 2
        9: "Random Nonsense" #(Act Weird) Will activate Path 2.1 or Path 2
        }
    
        input_text = input("nope, seems like you are gonna have to go to the office again [press enter go there]...\n")
        model = SetFitModel.from_pretrained("ckpt/", local_files_only=True)
        output_probs = model.predict_proba(input_text)
        output_probs = output_probs.tolist()
        #print(f'list of class probabilities: {output_probs}')

        max_conf = max(output_probs)
        max_class = output_probs.index(max_conf)
        confidence_lvl = 0.4
        if class_label_map[max_class] in ["Time Enquiry","Small Talk","Random Nonsense","Greeting","Farewell","Positive Confirmation"] and max_conf > confidence_lvl:
            print("just leave already")
            self.win_1()
            
        elif class_label_map[max_class] in ["Help","Escalation to Human","Request Joke"] and max_conf > confidence_lvl:
            print("No more questions")
            self.lose_1()
        else:
            self.outcome_4()
            
        return self.outcome_2

        
    def outcome_3(self):
        #print("outcome_3")
        print("Mr M. Anager")
        print("if you tell me what the first thing you have to do once you enter the class I'll let you live.")
        print("""\                                                     
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▒▒▒░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░▒▒▒▒▒▓▓▓▒░░░░░░░░░░░░▒▓▓▓▒▒▒▒▒▓▓▒░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▒▒▒▒░░░░░░░░░▒▓▓▒▒░░░░░░░▒▓▓░░░░░░░░░▒▒▓▒░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░▒▒▒░░░░░░░░░░░░░░░▓▓▓▓▒░░░▒▓▒░░░░░░░░░░░░░▒▓▒░░░░░░░░░░░░░
        ░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░░░░▒██░░░▒█▓░░░░░░░░░░░░░░░░▒▓░░░░░░░░░░░░
        ░░░░░░░░░▒▒░░░░░░░░░░░░░░░░░░░▒▓▓▓▒▒▓▓▓▒░░░▒▒▓▓▓▒░░░░░░░░░▓▒░░░░░░░░░░
        ░░░░░░░░▒▒░░░░░░░░░░░░░░░░░▒▓▓▒▒▒▒▒▒▒▒▓▓█▓▓▓▓▓█▓░░░░░░░░░░░▓▒░░░░░░░░░
        ░░░░░░░▒▒░░░░░░░░░░░░░░░░▓█▒▒▒▒▒▒▒▓▒▓▒▓▒▒▓█▓▓▓▓▓▒▒░░░░░░░░░░▓░░░░░░░░░
        ░░░░░░░▒░░░░░░░░░░░░░░░░▓▒░▒▒▓▒▓▓▓▓▓▓▓▒▒▒▓▓▓█▓▓▓▓▓▓▓▓▓▒░░░░░░▓░░░░░░░░
        ░░░░░░▒▒░░░░░░░░░░░░░░░░░▒▒▒░░▒▒█▓█▓▓▓▓▓▓▒▒▓▓▓▓█▓▓▓███▒░░░░░░▓░░░░░░░░
        ░░░░░░▒░░░░░░░░░░░░░░░░░░▒▓▓▓▓▓▒▓▓▓▓▓▓▓▒▓▓▒▓▓▓▓█▓▓▓▓▓▓░░░░░░░▒▒░░░░░░░
        ░░░░░░▒░░░░░░░░░░░░░░░░▒▒▓▓▓▓█▓▓▓█▓▓▓▓▓▓▓▓▓▓▓▓▓█▓▓▓█████▓█▓░░░░░░▒░░░░
        ░░░░░░░▒░░░░░░░░░░░░░▒█▓▒▒▒▒▒▒▒▒▓▒▒▓▓▓▓▓▒░░░░▒████████████▒░░░▒▓▓▒▒▒░░
        ░░░░░░░▒░░░░░░░░░░░▓███▓▓▓▒▒▒▓▓█▓▓▓▒░░░░░░░▓███████████▓▓▓▓▓▓▓▒▓▓▓█░░░
        ░░░░░░░░▒░░░░░░░▒██▓▒▓▓▒░░░░▒▓▓▓▒░░░░░░░░▓█████████▓▓▓▓▓▓▓▓▓██▓▓███░░░
        ░░░░░░░░▒░░░▒▒▒█████▒▓█▒░░░░▒░▒░░░░░░░▒▓██████████▓▓▓▓▓▓▓▓▓▓▓▓█▓▓█░░░░
        ░░░░░░░░░▒▓▓▓▓█████▒░▒█▒▒▒░░▒██░░░░░▒█████████▓██▓▓▓▓▓▓▓██▓▓▓▒▓▓██░░░░
        ░░░░░░▓▓███████████░░░█████▓█▓▒░░░▒█████████████▓▓▓▓▓▓▓██▓▓▓▒▓▒▓▓▓▒░░░
        ░░░░░░░████▓▓█████▒░░░▓████▓░░░░▒▓█████████████▓▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒░░
        ░░░░░▒▒▓██▓▓██████░░░░▓███▒░░░░▒██████████████▓░▓▓▓▓▓▓▓▓▓▓▓▒▓▓▓▓▓▒▒▓░░
        ░░░░░░▓██▓▓███████░░░░███▒░░░░▓███████████████░░▒▒░░▒▓▓▓▓▓▓▓▓█▓██▓▓▓▒░
        ░░░░░▒███▒▒███████░░░████▒░░░▓███████████████░░░░░░░░▒▓▓▓▓███████▓█▓█▒
        ░░░▒▒██▓▓▒▒███████░░▓████▓░░████████▒▒▓██████▒░░░░░░░░░▒▓▓▓▓█▓▓▓██▓▓██
        ░░░▒███▓▒▒▓███████░░██████░█████████▓██▒▓█████▒░░░░░░░░░░▒▓▓▓▓▓▓▓▓▓▓▓▓
        ░░░▓████▓▒████████▓▓███████████████████████████▒░░░░░░░░▒░▓▓▓████▓▓██▓
        ░▒▓██▒▒▒░▒█████████████████████████████████████▓░░░░░░░░░░░▓▓██▓▓▓▓▓▓▓
        ░▓▒░░░░░▒░▓█████████████████████████████████████░░░░░░░░░░░░░░▒▒▓▓▓▓▓█
        ▒░░░░░▒▒░░▓██████████████████████████████████████░░░▒░░░░░░░░░░░░▒████
        ░░░░▒▓▒▒▒░▒████████████████████████▓▓▓▓▓▓▓████████▒▒░▒▓▒▒▒▒▒▒░░░░░░▓█▓
        ░▓▓▓▓▓▓▒▓▒░██████████████████████████▓▓▓▓▓▓▓███████▓▓▓▓▒▓▓▓▓▓▓▒░░░░░▒▓
        █▓▓▒▓▓▓▓▒▒░▓████████████████▓▓▓██████████▓▓▓▓▓▓███▓▓▓▒▓▓▓▓▓▓▓▓▓▓░░░░░▒
        █▓▓▓▓▓▓▓▓▒░▒███████████████████▓▓▓▓██████░░▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▓▓▓▓▓▓░░░░░
        █▓▓▓▓▓▓▓██▓▓█████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█▓▓▓▓▓█▒░░░░
        ██▓▓██████▓██████████▓███████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█▓▓▓▓▓██▓░░░░░
        ▓██▓███████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓█▓▓████▓▓███▓░░░░░░
        ▒▓█████████████████████████████████████████▓▓▓▓▓▓▓███████▓▓▓▓▓▒░░░░░░░
        ░░▓██████████████████████████████████████████████████████▓▒▒░░░▒▓██░░░
        ░░░░▓█████████████████████████████████████████████████████████████▓▒░░
        ░░░░░▓██████████████████████████████████████████████████████████▓▓▒░░░
        ░░░░░██████████████████████████████████████████████████████████▓▓█▓░░░
        ░░░░▒▓█▓▓█████████████████████████████████████████████████████████▓▓░░
        ░░░░░██████████████████████████████████████████████████████████▓█▓▓█▓▒
        ░░░░▓██████████████████████████████████████████████████████████████▓▓▓
        ░░░░▒▓███████████████████████████████████████████████████████▓█████▓▓▓
        ░░░░▒█▓▓████████████████████████████████████████████████████▓▓▓▓██▓▓█▓
        ░░░░░▒▓▓████████████████████████████████████████████████████▓▒▓▒▓▓█▓█▓
                    """)
        correct_seats = ['seats', 'open seats', 'seats app',]  
        seats = input("[You concentrate and remember the thing you always forget]\n")
        # Now check if name is valid
        if seats in correct_seats:
            input("You nailed it! now toss the coin, heads you are out! [press enter to toss coin]\n")
            coin_toss = ['heads',"tails"]           
            coin_toss_result = random.choice(coin_toss)
            print(coin_toss_result)  # Print the randomly chosen response
            # Check the selected response
            if coin_toss_result == 'heads':
                self.win_1()
            elif coin_toss_result == 'tails':
                self.lose_1()
        else:
            print(f'{seats}?? really? here is a clue try again')
            print(self.shuffle_word())
            return self.lose_1()
        
    def outcome_4(self):
        #print("outcome_4")
        print("Wait why are you back here?")
        print("""\                                                                                                                       
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓█▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓██▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▓██▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓███▓░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▓███▒▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▓█████▓▓▒░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒█▓▓█████▓▓▓▓▓▓▒▒▒░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▒▓███████▓▓▓▓▓▓▓▓▓▒▒░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▒▒▓▓▓████████▓▓█▓▓▓▓▓▓▒░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▓▒▒▓▓▓▓███████▓▓▓▓▓████▓▓░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▓▓▓▒▓▓▓▓███▓▓▓▓█▓▓▓▓▓▓▓███▓▒░░░░░▒░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▓▓▓█▒▓█▓▓▓▓▓▓▒▒▒▓▓▓▓▓▓▓█████▓▒░░▒▒▓▒░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░▒░░▒▓▓▓▓▓▓▓▓█▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓███████▓▓▓██▓░░░░░░██
        ░░░░░░░░░░░░░░░░░░░░▒▒░▒▓▓▒▓▓████▓▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓▓█████▓▓▓▓▒░░░░░░░▒██
        ▒░░▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▒▒▓▓▓▒▒▓▓▓█████▓░▒▒▒▒▒▓▓▓▓▓▓▒▒▒▓█████▓▓▒░░░░░░░░░▒██
        ▒███████████▓▓▓██████████████████▓▒▒▒▒▒▓▒▒▒▒▒▓▓▓▓███████▒▒░░░░░░░░░▓██
        ████████████████████████████████▓▓▒▒▒▒▒▒▒▒▒▒▓▓█████████▓░▒░░░░░░░░░▓██
        ▓███████████████████████████████▓▓▓█▓▓▓▓▓▓█████████████▒░░░░░░░░░░░██▓
        ▒██████████████████████████████▓▓▓▒▓██████████████████▓▒░░░░░░░░░░░██▓
        ▓██████████████████████████████▓▓▓▒▒▓████████████████▓▓░░░▒░░░░░░░░██▓
        ▓███████████████████████████████▒▒▒▒▒▒███████████████▓▓░░░░░░░░░░░░██▓
        ░▓██████████████████████████████▓░▒▒▒▒▓██████████████▓▒▒░░░░░░░░░░░██▓
        ▒░███████████████████████████████▒░▒▒▒▓███████████████▓░░░░░░░░░░░▒██▓
        ▒▒████████████████████████████████▒▒▒▒████████████▓███▒░░░░░░░░░░░▒██▓
        ▓▓▒████████████████████████████████▒▒▓███████████▓▓▓▓▒▒░░░░░░░░░░░▓██▓
        ▒░░▓█████████████████████████████████████████████▓▓▓▓▒░░░░░░░░░░░░▓██▓
        ▒▒▒▒██████████████████████████████████████████████▓▒▒▓▒░░░░░░░░░░░▓██▓
        ░░▒▓███████████████████████████████████████████████▓▒▒▒▒░░░░░░░░░░████
        ▓░░▒▓█████████████████████████████████████████████▓▓▓▒▒▓▓▒░░░░░░░░████
        ▒░░░░▓█████████████████████████████████████████████▓▒▒▓▒▒░░░░░░░░░████
        ▒▒▒▒▒▒███████████████████████████████████████████████▓▒▒▓▒▒░░░░░▒▒████
        ▒▒▒▒▒▒▓███████████████████████████████████████████▓▒░░░░▒▓▓▓▓▒▒▒▒▓████
        ▓▓▒▒▒▒▒█████████████████████████████████████████▓░░░▒▒▒▒▒▓▓▒▒░░░▒▓████
        ░░░▒▓▓▒█████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▒░░░▒▓████
        ▒▓█████████████████████████████████████████▓█████████████████▓▓▒▒▓████
        ███████████████████████████████████████▓▓▓████████████████████████████
                    """)
        class_label_map = {
        0: "Greeting", #Will trigger ask again 
        1: "Farewell", #Will trigger ask again
        2: "Positive Confirmation", #Will activate Path 0 (Game Over) readyyyyy
        3: "Negative Confirmation", #(Dont give name) Will activate Path 2 readyyyy
        4: "Small Talk", #(Small Talk) Will activate Path 2 readyyy
        5: "Time Enquiry", #(Small Talk) Will activate Path 2 readyyy
        6: "Help", #(Ask Question) Will activate Path 1 r
        7: "Escalation to Human", #(Ask Question) Will activate Path 1 r
        8: "Request Joke", #(Act Weird) Will activate Path 2.1 or Path 2
        9: "Random Nonsense" #(Act Weird) Will activate Path 2.1 or Path 2
        }
    
        input_text = input("(-you feel the urge of saying something dumb-)\n")
        model = SetFitModel.from_pretrained("ckpt/", local_files_only=True)
        output_probs = model.predict_proba(input_text)
        output_probs = output_probs.tolist()
        #print(f'list of class probabilities: {output_probs}')

        max_conf = max(output_probs)
        max_class = output_probs.index(max_conf)
        confidence_lvl = 0.4
        if class_label_map[max_class] == "Random Nonsense" and max_conf > confidence_lvl:
            print("just leave already")
            self.win_1()
            
        elif class_label_map[max_class] == "Request Joke" and max_conf > confidence_lvl:
            print("what? sorry not into jokes and honestly into this conversation, dead.")
            self.lose_1()
        else:
            self.manager_call_path_1()
            
        return self.outcome_4()

            

    def shuffle_word(self): #used this stackoverflow to learn how to do it https://stackoverflow.com/questions/6181304/are-there-any-ways-to-scramble-strings-in-python
        word = list("seats")
        shuffle(word)
        return ''.join(word)
    
    def win_1(self):
        print("""\                                                     
        ██████████████████████████████████████████████████████████████████████
        ██████████████████████████████████████████████████████████████████████
        ██████████████████████████████████████████████████████████████████████
        ██████████████████████████████████████████████████████████████████████
        ██████████████████████████████████████████████████████████████████████
        ██████████████████████████████████████████████████████████████████████
        ██████████████████████████████████████████████████████████████████████
        ███████████████████████████▒▓▓████████████████████████████████████████
        ██████████████████████████▒░░░░░░▒▓▓▓▓████████████████████████████████
        █████████████████████████▓▒░░░░░░░░░░░▒▒▓▓▓███████████████████████████
        █████████████████████████▒░░░░░░░░░░░░░░░░░▒▒▓▓▓██████████████████████
        ██████████████████████▓█▓▒░░░░░░░░░░░░░░░░░░░░░░▒▒▓▓██████████████████
        ██████████████████████▓█▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓███████████████
        █████████████████████▓█▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒███████████████
        █████████████████████▓█▒░░░░░░░░░░░░░░░░░░░░░░░░░░░▒░░▓██████████████▓
        ████████████████████▓█▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▒░█████████████▓▓▓
        ███████████████████▓█▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▓▒▒████████████▓▓▓▓
        ███████████████████▓█▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒░▓████████████▓▓▓▓
        ██████████████████▓█▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓░░████████████▓▓▓▓▓
        ██████████████████▓█▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒░▒█▓██████████▓▓▓▓▓
        █████████████████▓█▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒░░▒█▓██████████▓▓▓▓▓
        █████████████████▓█▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓░░▓████████████▓▓▓▓▓
        ████████████████▓█▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒▒░░█▓██████████▓▓▓▓▓▓
        ███████████████▓██▒░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒▓▒░▒█▓██████████▓▓▓▓▓▓
        ███████████████▓█▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒▒▓░░▓█▓██████████▓▓▓▓▓▓
        ██████████████▓██▒░░░░░░░░░░░░░░░░░░▒░░░░░░░▒▒▒▒▓░░█▓███████████▓▓▓▓▓▓
        ████████████████▒▒░░░░░░░░░░░░░░░░░░▒░░░░░▒▒▒▒▒▓▒░▒█▓███████████▓▓▓▓▓▓
        ███████████████▓▒░░░░░░░░░░░░░░░░░░▓░░░▒▒▒▒▒▒▓▒▓░░▒█▓███████████▓▓▓▓▓▓
        ███████████████▒░░░░░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒▓▓▓▓░░▓█████████████▓▓▓▓▓▓
        ██████████████▓▒░░░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒▓▓▓▓▓▒░▒██████████████▓▓▓▓▓█
        ██████████████▓░░░░░░░░░░░░░░░░░░░░▒▒▒▒▓▓▓▓▓▓▓▓░░▒█████████████▓▓▓▓▓▓▓
        █████████████▓▒░░░░░░░░░░░░░░░░░░░▒▓▓▓▓▓▓▓▓▓▓▓▓░░██████████████▓▓▓▓▓▓▓
        █████████████▓░░░░░░░░░░░░░░░░░░░▒▓▓▓▓▓▓▓▓▓▓▓█▒░▒██████████████▓▓▓▓▓▓▓
        ████████████▓▒░░░░░░░░░░░░░░░░░░▒▓▓▓▓▓████████▒░▒██████████████▓▓▓█▓██
        ████████████▓░░░░░░░░░░░░░░░░░░░▒▓▓▓▓▓████████░░▓████████████████▓████
        ███████████▓▒░░░░░░░░░░░░░░░░░░▒▓▓▓▓▓█████████▒▒██████████████████████
        ███████████▓░░░░░░░░░░░░░░░░░░░▒▓▓▓▓██████████▓▓██████████████████████
        ██████████▓▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░▒▓▓██████████▒▓██████████████████████
        ████████▓▒░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░▒▓███████▓░░███████████████████████
        ██████▓░░░░░░░░░░░░▒░░░░░░░▒▒▒▒▒▒▓▓▓▒▒▒▓████▒░▒███████████████████████
        ████▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒▓▓▓▒▓█▒▒▓███████████████████████
        ██▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒▒░░▒░▒███████████████████████
        ▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓█████████████████████
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒███████████████████
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓█████████████████
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓███████████████
                            """)
        print("Well well well it seems like luck was by you side! get back to work now.")
        exit()
        return self.win_1()
    
    def lose_1(self):
        print("""\                                                     
                                                        .         .                          
            ,o888888o.             .8.                   ,8.       ,8.          8 8888888888   
        8888     `88.          .888.                 ,888.     ,888.         8 8888         
        ,8 8888       `8.        :88888.               .`8888.   .`8888.        8 8888         
        88 8888                 . `88888.             ,8.`8888. ,8.`8888.       8 8888         
        88 8888                .8. `88888.           ,8'8.`8888,8^8.`8888.      8 888888888888 
        88 8888               .8`8. `88888.         ,8' `8.`8888' `8.`8888.     8 8888         
        88 8888   8888888    .8' `8. `88888.       ,8'   `8.`88'   `8.`8888.    8 8888         
        `8 8888       .8'   .8'   `8. `88888.     ,8'     `8.`'     `8.`8888.   8 8888         
        8888     ,88'   .888888888. `88888.   ,8'       `8        `8.`8888.  8 8888         
            `8888888P'    .8'       `8. `88888. ,8'         `         `8.`8888. 8 888888888888 
                                                                                
            ,o888888o.     `8.`888b           ,8' 8 8888888888   8 888888888o.   
        . 8888     `88.    `8.`888b         ,8'  8 8888         8 8888    `88.  
        ,8 8888       `8b    `8.`888b       ,8'   8 8888         8 8888     `88  
        88 8888        `8b    `8.`888b     ,8'    8 8888         8 8888     ,88  
        88 8888         88     `8.`888b   ,8'     8 888888888888 8 8888.   ,88'  
        88 8888         88      `8.`888b ,8'      8 8888         8 888888888P'   
        88 8888        ,8P       `8.`888b8'       8 8888         8 8888`8b       
        `8 8888       ,8P         `8.`888'        8 8888         8 8888 `8b.     
        ` 8888     ,88'           `8.`8'         8 8888         8 8888   `8b.   
            `8888888P'              `8.`          8 888888888888 8 8888     `88. 
                            """)
        print("Great! You are dead\nYou screwed up some may say, try again,\nalthough maybe you cant(?) ")
        exit()
        return self.lose_1()

    # Respond to Time Enquiry intent
    def get_time(self):
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print(f"The time is {current_time}")
        return f"The time is {current_time}", self.manager()
    
    def get_time_2(self):
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print(f"Lets see... Oh its {current_time} lunch time! wait over there")
        return f"The time is {current_time}", self.manager()

    # Respond to Help intent
    def help(self):
        input("here is the paperwork, please sign here here here here...[press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...press enter to start signing]\n")
        input("[go on...almost there]\n")
        input("[go on...almost there]\n")
        input("[go on...almost there]\n")
        input("[go on...almost there]\n")
        input("[go on...almost there]\n")
        input("[go on...almost there]\n")
        input("[go on...almost there]\n")
        input("[go on...almost there]\n")
        input("[one more]\n")
        input("[Last one I promise]\n")
        self.manager_call_path_1()
        return self.help

    # Respond to Escalate To Human intent
    def escalate_to_human(self):
        print('I am passing you over to a manager')
        coin_toss = ['heads',"tails"]           
        coin_toss_result = random.choice(coin_toss)
        #print(coin_toss_result)  # Print the randomly chosen response
        # Check the selected response
        if coin_toss_result == 'heads':
            self.outcome_1()
        elif coin_toss_result == 'tails':
            print('sike you tought')
            self.lose_1()
        
        return self.escalate_to_human


    def manager_call_path_1(self):
        print('All right, let me see if theres someone that can help you')

        coin_toss = ['heads',"tails"]           
        coin_toss_result = random.choice(coin_toss)
        #print(coin_toss_result)  # Print the randomly chosen response
        # Check the selected response
        if coin_toss_result == 'heads':
            self.outcome_1()
        elif coin_toss_result == 'tails':
            self.outcome_2()

        return self.manager_call_path_1()

    # Respond to Request Joke intent
    def get_joke(self):
        # Jokes courtesy of Bob Mortimer, sourced from: https://thenorthernhalf.wordpress.com/2020/11/23/peter-beardsleys-joke-book/
        jokes = [
            "Have you tried that new coconut shampoo? It leaves your coconuts looking fabulous.",
            "This bloke said he was going to attack me with his guitar. I said is that a fret?",
            "I told me wife I got a job at the bowling alley. Ten pin she said. No it’s a permanent post I replied.",
            "I went to the local video shop and said could I borrow Batman Forever? He said, no you have to bring it back tomorrow.",
            "What has 4 wheels and flies? A bin lorry."
        ]
        return random.choice(jokes)
    
    def randomness(self):
        jokes = [
            "...what?",
            "nope",
            "thats really weird honestly",
            "welp",
            "insanity maybe thats what it was"
        ]
        return random.choice(jokes)
    
    def blood_type_options(self):
        blood_type_variations = ['A-positive', 'A positive', 'A+', 'a+', 'A-negative', 'A negative', 'A-', 'a-',
                                'B-negative', 'B negative', 'B-', 'b-', 'AB-positive', 'AB positive', 'AB+', 'ab+',
                                'AB-negative', 'AB negative', 'AB-', 'ab-', 'O-positive', 'O positive', 'O+', 'o+',
                                'O-negative', 'O negative', 'O-', 'o-']
        
        while True:
            blood_type = input("[Enter to Continue]") 
            if blood_type in blood_type_variations:
                return 'blood type'
            
    #def user_is_upset(input_str):
        #
    # Generate response for the user 
    def generate_response(self, processed_input):
        class_label_map = {
    0: "Greeting", #Will trigger ask again 
    1: "Farewell", #Will trigger ask again
    2: "Positive Confirmation", #Will activate Path 0 (Game Over) readyyyyy
    3: "Negative Confirmation", #(Dont give name) Will activate Path 2 readyyyy
    4: "Small Talk", #(Small Talk) Will activate Path 2 readyyy
    5: "Time Enquiry", #(Small Talk) Will activate Path 2 readyyy
    6: "Help", #(Ask Question) Will activate Path 1 readyyy
    7: "Escalation to Human", #(Ask Question) Will activate Path 1 readyyy
    8: "Request Joke", #(Act Weird) Will activate Path 2.1 or Path 2 readyyy
    9: "Random Nonsense" #(Act Weird) Will activate Path 2.1 or Path 2 readyyy

}
        
        blood_type_variations = ['A-positive', 'A positive', 'A+', 'a+', 'A-negative', 'A negative', 'A-', 'a-',
                             'B-negative', 'B negative', 'B-', 'b-', 'AB-positive', 'AB positive', 'AB+', 'ab+',
                             'AB-negative', 'AB negative', 'AB-', 'ab-', 'O-positive', 'O positive', 'O+', 'o+',
                             'O-negative', 'O negative', 'O-', 'o-']
        
        model = SetFitModel.from_pretrained("ckpt/", local_files_only=True)
        input_text = input("Name & Blood type: ")
        output_probs = model.predict_proba(input_text)
        output_probs = output_probs.tolist()
        #print(f'list of class probabilities: {output_probs}')

        max_conf = max(output_probs)
        max_class = output_probs.index(max_conf)
        confidence_lvl = 0.3 #since if the user responds their name and not blood type its issuing a 0.34

        #print(f"Predicted class: {max_class} with confidence {max_conf:.4f} which is intent '{class_label_map[max_class]}\n\n\n'")
        
        #(Dont give name) Will activate Path 2
        if class_label_map[max_class] == "Negative Confirmation" and max_conf > confidence_lvl:
            #print({max_class})
            print("""\                                                     
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░█▓░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░▓▓▓▒░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓░░░░░░░░░░░░▒▓▓▒▒▒▒▓▓▓▓▒▒▒░░░░░░░▒▓█▓▒░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓▓▒░░░░░▒▓▒▒▒▓▓▓▓▓▒▓▓▓▒▒▒▓▓▓▓▒░▒▒░▓██▓░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓██▒░░░▒▒▓▓▓▓██▓▓▓▒▓▓▓▓▓▒▒▒▓▓▒▓▓▓████▒░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▓▓▓█▓▒░▓▓▓▓▓▓██▓▓▓▓▓▓▓▓▓▓▓▓▓████████▓░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒▓▓█████████▓█▓▓▓▓▓▓▓▓▓▓▓▓▓▓███████▓░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░▒▓▓▓▓▓███████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█▓▓▓▓▓▒░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░▓▓▓█████▓▓▓▓▓▓▓▓▓▓▓▓▓▓█▓▓▓▓▓▓▓▓▒▒░▒░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░▒░▓██████▓▓▓▓▓▓▓▓▓█▓▓▓▓▓▒▒▓▓▓▓▓▓▓▓▒░▒░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░▒░▒██████▓▓█▓▓██▓▓▓█▓▓▓▓▓▒▓▓▓▓▓▓▓▓▓▓▒░▒░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒░░▓█████▓▓▓██▓███▓▓▓▓█▓█▓███▓▒█▓▓▓▒▒▒░░▓░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒░▓██████▓▓▓▓██████▓█▓█▓▒▓▓▒▓▒▓▓▒▒▒▓▓▓░▒▒░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒▓▓██████▓▓███████▓▒▒▓▓▓▓▒░▒▒▓▓▒▒░░▓█▓▓▒░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▒░▒██▓▓▓▓█▓▓▓█▓▒▓▓▒▒▒▒▓▒▒▒▓▓▓▓▓▒▒░░░█▓▓▓▓░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░▓▒▓▓█████▓█▓▓▓▓▓▒▒▒▒▒▒▓▓░░▒░▒░▒▒▒░░░▒▓▓▓▓▓░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░▒█▓▓█▓██▓███▓▓▓█▓▓▓▓▒▒▒░░░░░░░▓▒▒░░░▓▓▓▓▓▓░░▒░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓▓▓▓█▓▓███▓▓▓▓▓▒▒░░░░░▒░░░░░▓▒▒░░░▓▓██▓▒░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░▒▒▓▓▓▒▓▓███▓▓▓▓▓▓█▓▒░░░░▒░░░░░▒▓▒░░░▓█▓█▓▒▒░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓▓▓▓▒████▓▓▓▓▓██▓▓█▓▓▒▒▒▒▒▒███▒▒░░░██▒░▒░░░░░░░░░░░░░██
        ░▒░░░░░░░░░░░░░▒▓▓▓▓███▓▓▓▓▓▓███▓▓▓▓▓████████▓▒░░░░░░░░░░░░░░░░░░░░▒██
        ▒░░▒▒▒▒▒▒▒▒▒▒▒▒▓▓███████▓▓▓▓▓▓████▓▓█████████▓▒▒░░░░░░░░░░░░░░░░░░░▒██
        ▒█████▓▓▓▓▓▓▓▓▓█████████▓▓█▓▓▓▓▓███▓▓█████████▒▒░░░░░░░░░░░░░░░░░░░▒█▓
        ▓█████▓▓▓▓▓▓▓▓██████████████████████▒█████████▒▒▒░░░░░░░░░░░░░░░░░░▓█▓
        ▓████▓▓▓▓▓▓▓▓█████████████████████████████████▒▒▒▒░░░▓▒░░░░░░░░░░░░▓█▓
        ▒███▓▓▓▓▓▓▓▓██████████████████████████████████▓▒▒▒▒░░▒█▒░░░░░░░░░░░██▓
        ▓███▓▓▓▓▓▓▓████████████████████████████████████▓▓▒▒▒▒▓█░░░░░░░░░░░░██▒
        ▒███▓▓▓▓▓▓▓████████████████████████████████████████▓███▒░░░░░░░░░░░██▒
        ░▓██▓▓▓▓▓▓▓▓████████████████████████████████████████████░░░░░░░░░░░██▒
        ▒▒██▓▓▓▓▓▓▓▓█████████████████████████████████▓▓█████████▒░░░░░░░░░▒██▒
        ▒▒▓██▓▓▓▓▓▓██████████████████████████████████▒░▓███████▒░░░░░░░░░░▒█▓▓
        ▓▒▒██▓███████████████████████████████████████░░░▓█████▒░░░░░░░░░░░▓█▓▓
        ▒░░▓█████████████████████████████████████████▒░░░░▒▒▒░░░░░░░░░░░░░▓█▓▓
        ▒▒▒▒█████████████████████████████████████████▓░░░░░░░░░░░░░░░░░░░░▓█▓▓
        ░░▒▓▓█████████████████████████████████████████▓▒░░░░░░░░░░░░░░░░░░██▓▓
        ▒░░▒▓███████████████████████████████████████████▓▓▒▒░░░░░░░░░░░░░░██▓█
        ▒░░░░▓███████████████████████████████████████████████▓▓▒░░░░░░░░░░████
        ▒▒▒▒▒▒███████████████████████████████████████████████████▓▒░░░░░▒▒████
        ▒▒▒▒▒▒▓█████████████████████████████████████████████████████▓▒░▒▒▓████
        ▒▒▒▒▒▒▒▓██████████████████████████████████████████████▓▓▓▓▓▒░░░░▒▓████
        ░░▒▒▒▒▒▓█████████████████████████████████████████▓▓▓▓▓▒▒▓▓▓▒▒░░░▒▓████
        ▒▓▓███████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▓████
        ████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█████
                    """)
            print("Seems like you don’t know anything then,\n2 things i asked for, maybe it was a lobotomy, i have to get this report sorted")
            
            response = self.respond_negative_confirmation()
            if response == 'Im calling the manager over':
                # start secret path 2.1
                return self.manager()

            else:
                # continue path 2
                name = input("I will ask again, at least give me your blood type to advance you through [Sign your Blood Type]\n")
                # Now check if name is valid
                if name in blood_type_variations:
                    print(f'{name} thank you for your cooperation, douchebag, now go over there')
                    #return self.blood_type_options()
                    print(f'--2 Hours later--')
                    return self.get_time()
                
                else:
                    # Select a random blood type and print it
                    blood_type_variations = [
                        'A-positive', 'A positive', 'A+', 'a+', 'A-negative', 'A negative', 'A-', 'a-', 
                        'B-negative', 'B negative', 'B-', 'b-', 
                        'AB-positive', 'AB positive', 'AB+', 'ab+', 
                        'AB-negative', 'AB negative', 'AB-', 'ab-', 
                        'O-positive', 'O positive', 'O+', 'o+', 
                        'O-negative', 'O negative', 'O-', 'o-'
                    ]

                    random_blood_type = random.choice(blood_type_variations)
                    print(f"you know, you look like a {random_blood_type}")
                    print(f'{random_blood_type} yeah lets go with that, sorry?\ndid you think this was going to be fair? now go to the other queue')
                    #add ascii of place 2
                    print(f'--2 Hours later--')
                    return self.get_time()

            
        #(Small Talk) Will activate Path 2 r
        elif class_label_map[max_class] == "Small Talk" and max_conf > confidence_lvl:
            #print({max_class})
            #print({max_class})
            print("""\                                                     
            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▓▒░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██▓░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓▒▒░░░░░░░░░░░░▒▒▓▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░▒██▓░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓▓▒░░░░░░░░░░▒▒▒▓██▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒░░░░░░▒▓██▓░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▓██▒░░░░░░░▒▒▒██▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒░▓███▒░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▓▓██▓▒░░░▒▒▓██▓▓▓▓▓▓▓▓▓█▓▓▓▓▓▓▓▓▓▓▓▓▒▒▓████▓▒░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▒▓▓███▓░░▒▓▓█████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█████████▒░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░▒▓█████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█████████▓░░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░▒▓▓▓██████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█▓████▓▓▒░░░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░░▒▓▓▓█▓██████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█▓█▓▓▓▒░░░▒░░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░░░▓▓▓▓██████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█▓██▓▓▒░▒▒▓▒▒░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░░▓░▓██▓███████▓█▓▓▓▓▓▓▓█▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░▒░▒███▓█▓▓████████▓▓▓▓▓█▓▓▓▓▓▓█▓▓▓▓▓▓▓▒▓▓▓▒▒▒░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░▒░▒▒█▓▓▓▓▓▓▓██████▓▓▓▓▓▓█▓▓▓▓▓▓██▓▓▓▓▓▓▓▓▓▓▓░░▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░▒░▓▓▒▓██▓▒▒██▓███▓▓▓█▓▓▓█▓▓██▓▓▓▓▓█▓▓▓██▓▓▓▓▒░░▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░█▓▓▓▒▒▒█▓▒▒▓▒▒▓███▓▓▓▓█▓████▓▓▓▓▓▓█▓█▓██▓▓▓▓▓▒░▓░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▓▓▒▒▓▓▒▒▒▒▒▒▒▒█████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓███▓██▓▓▓▓▒▒▓▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▓▒░░▓█▓▒▒▒▒▒▒▒▒▓██████████▓▓▓▓▓▓████▓▓▓▓████▓▓▓▒▒▓░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▒░▒▓████▓▒▒▒▒▒▒▒███▓▓▓▓▓▓▓███▓█▓▓▓▓▒▒▓▓██▓█▓▓▓▓▓▒▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▓▓▓▓▓████▓▒▒▒▒▒▒▒██▓▓▓▓▒▒▓▓█▒▒▓▓▒▒▒▒▒▓██▓▓██▓█▓▓░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▒▓▓▓██▓██▓▒▒▒▒▒▒▓██▓▓▓▓▓▓▓▒▒▒░▒▓▓▓▒▓█▓▓▓▓████▓▓▒▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░▒▓▓██▓▓██▓▒▒▒▓▓█▓██▓▒▒▒▒▒▒▒▒▒▒▒▒▒░██▓▓▓▓██▓▓▓▓░▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░▒▓▓██▓▓██▓███▓▓█▓█▓▒▒▒▒▒▒▒▒▒▒▒▒▒███▓▓▓▓█▓▓▓▓▒░▒░░░░░░░░░░░░▒▓▓
            ░▒▒░░░░░░░░░░░░░░░▒░▒▓▓▓▓▓████▓▒▓███▓▓▓▒▒▒▒▒▒▒▓▓██▓▓█▓▓▓█▓▒░▓▒░░░░░░░░░░░░░░░▓██
            ▒▒░░░░░░░░░░░░▒▒▒▒▓▓▓▓███▓██▒▒▓▓▓██▓██▓▓▓▓▓▓▓███████▓▓▓▓░░░░░░░░░░░░░░░░░░░░░▓██
            ▒▒▒▓█▓▓▓▓▓██▓▓▓▓▓███████████▓▒▒▓▓▓▓▓█████▓████▓▓▓▓▓▓▓█▓██▓░░░░░░░░░░░░░░░░░░░███
            ▓█████████████▓▓████████████▒▓▓▒▒▒█▓▓▓▓▓████▓▓▓▓▓▓▓▓██████▒░░░░░░░░░░░░░░░░░░███
            ████████████████████████████▓▒▒▒▒▒██▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓████████▓▒░░░░░░░░░░░░░░░░██▓
            ▓███████████████████████████▒▒▒▒▒▒▓▓█▓▓▓▓▓▓▓▓▓▓▓██▓██████████▓░░░░░░░░░░░░░░░██▓
            ▒██████████████████████████▓▒▒▒▒▒▒▓██▓▓▓▓▓▓▓▓▓▒▓▓▓▓███████████▒░░░░░░░░░░░░░▒██▓
            ▓██████████████████████████▓▒▒▒▒▒▒▒█▓▓▓▓▓▓▓▓▓▒▒▒▓███▓▓████████▒░░░░░░░░░░░░░▒██▓
            ▓██████████████████████████▒▒▒▒▒▒▒▒███▓▓▓▓▒▒▒▒▒▒██████▓▓██████▒░░░░░░░░░░░░░▒██▒
            ▒▓█████████████████████████▒▒▒▒▒▒▒▒██▓████▓▓▒▒▓███████████████▒▒░░░░░░░░░░░░▓██▓
            ░▒█████████████████████████▒▒▒▒▒▒▒▒███████████████████████████▓▓▒░░░░░░░░░░░▓██▒
            ▒▒▓████████████████████████▓▒▒▒▒▒▒▒████████████████████████████▒░░░░░░░░░░░░███▓
            ▒▒▓█████████████████████████▓▒▒▒▒▒▒███████████████████████████▓░░░░░░░░░░░░░██▓▓
            ▓▓▒▓██████████████████████████████████████████████████████████░░░░░░░░░░░░░░██▓▓
            ▒▒░░██████████████████████████████████████████████████████████░░░░░░░░░░░░░▒██▓▓
            ▒▒▒▒▓█████████████████████████████████████████████████████████▒░░░░░░░░░░░░▒██▓▓
            ░░▒▓▓██████████████████████████████████████████▓██████████████▒░░░░░░░░░░░░▒████
            ▒▒▒▓▓█████████████████████████████████████████████████████████▓░░░░░░░░░░░░▓████
            ▓░░░░▓█████████████████████████████████████████████████████████▒░░░░░░░░░░░▓████
            ▒░░░░░▓█████████████████████████████████████████████████████████▓░░░░░░░░░░▓████
            ▒▒▒▒▒▒▒███████████████████████████████████████████████████████████▓▒░░░░▒▒▒█████
            ▒▒▒▒▒▒▒▓█████████████████████████████████████████████████████████████▓▒▒▒▓▒█████
            ▓▓▒▒▒▒▒▒████████████████████████████████████████████████████████▓▓▓▓░░░░░▓▒█████
            ░░▒▒▓▓▒▒█████████████████████████████████████████████████▓▓▓▓▓▒▒▓▓▓▓▒░░░░▒▒█████
            ░▒▒▓████████████████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒█████
            ███████████████████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓██▓▓█████
            ████████████████████████████████████████████████████████████▓▓▓▓████████████████
                    """)
            print("nah i dont have time for small talk now\n")
            
            response = self.respond_negative_confirmation()
            if response == 'Im calling the manager over':
                # start secret path 2.1
                return self.manager()

            else:
                # continue path 2
                name = input("I will ask again, at least give me your blood type to advance you through [Sign your Blood Type]\n")
                # Now check if name is valid
                if name in blood_type_variations:
                    print(f'{name} thank you for your cooperation, douchebag, now go over there')
                    #return self.blood_type_options()
                    print(f'--2 Hours later--')
                    return self.get_time()
                
                else:
                    # Select a random blood type and print it
                    blood_type_variations = [
                        'A-positive', 'A positive', 'A+', 'a+', 'A-negative', 'A negative', 'A-', 'a-', 
                        'B-negative', 'B negative', 'B-', 'b-', 
                        'AB-positive', 'AB positive', 'AB+', 'ab+', 
                        'AB-negative', 'AB negative', 'AB-', 'ab-', 
                        'O-positive', 'O positive', 'O+', 'o+', 
                        'O-negative', 'O negative', 'O-', 'o-'
                    ]

                    random_blood_type = random.choice(blood_type_variations)
                    print(f"look now you are a {random_blood_type}")
                    print(f'{random_blood_type} you arent?\ndont care wait there')
                    #add ascii of place 3
                    print(f'--4 Hours later--')
                    return self.get_time()
            
        #(Small Talk) Will activate Path 2
        elif class_label_map[max_class] == "Time Enquiry" and max_conf > confidence_lvl:
            #print({max_class})
            print("Seems like you don’t know anything then,\n2 things i asked for, maybe it was a lobotomy, i have to get this report sorted")            
            #print(f"Current Confidence Lvl to pass is {confidence_lvl}\nthis AI current Confidence is {max_conf:.4f}")
            self.get_time_2()
            
        #(Ask Question) Will activate Path 1
        elif class_label_map[max_class] == "Help" and max_conf > confidence_lvl:
            #print({max_class})
            #print(f"Current Confidence Lvl to pass is {confidence_lvl}\nthis AI current Confidence is {max_conf:.4f}")
            print("""\                                                     
            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░█▓░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░▓▓▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▓░░░░░░░░░░▒▒▒▒▓▓▓▒▒░░░░░░░░░░░░░░▒▓█▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▓▓▒░░░░░▒▓▓▓▓▓▓▓▓▓▓▓▓▒░░░░░░░▒▒▒▒░▓██▓░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▓██▒░░░▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒░░░░░▓▓▓▓████▒░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▓▓▓█▓▒░▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒░░▒▒▒░▒██████▓░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓▓██████▓▓▓▓▓░▒▒▒░░░▓▓▓▓▓▓▓▓▓▓███▓▓░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▒▓▓▓▓▓██▓▓▓▓█▓▓▓▓▓▓▓▓▒▓▓▓▓▓▓▓▓█▓▓▓▒░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░▓▓▓▓██▓▓██▒▓▓▓▓▓▓▓▓░▒▓███▓▓▓██▓▒░▒▒░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░▒░▓████▓██▓░▒▓▓▓▓▓▓▓░░░▒██▓▓▓█▓▓░░▒░▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▒░▒▓████▓██▒░░▒▓▓▓▓▓░░░░▒▒██▓▓█▓▓▓░░░░▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒░░▓█████▓██▓▒▒▒▒▓█▓█▒▓███▓████▒▒▓▓▓▒░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▒▓█████████▓████▓███▓▓█▓▓▒███▓░▒▓▓▓▓▒▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▓▓▓███████▓▓▒▓▓▓▓█▒▒▓▓▓▓▓▓▓██▒▒▓▓▓▓▒▒▒▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒▓▒▒▓▓██▓██▓█▓▒▒▓▒▒░░░░▒▒▒░▒▓█▓▓▓▓▓█▓▓▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░▒▓░░▒▓██▓▓▓▓█▓█▒░░░░░░░▒▒░░░▓▓▓▓▓▓▓▓▓█▓▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒░░▓███▓▓▓▓█▓█▓▒░░░▓▒▒▒▒░░▓▓▓▓▓▓▓▓▓▓▓█▓▓▒░░▒░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒░▒█▓▓█▓▓▓▓███▓▓▒▒▒░░░░░░▓█▓▓▓▓▓▓▓▓▓▓▒▒▓▒▒░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓▓▒▒▓▓▓▓▓████▓██▓▓▓▒▒▓▓████▓▓▓▓▓▓▓▓▓░░▒▒░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓░░░░▓▓▓▓███████████████████▓▓▓▓▓▓▓▓░░▒▒░░░░░░░░░░░░██
            ░▒░░░░░░░░░░░░░░▓▒▒▒░▓▓▓███████████████████▓██▓▓▓▓▓▒░░░░░░░░░░░░░░░▒██
            ▒░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓███████████▓▓▓▓▓▓▒░▓█████▓▓▓▒░░░░░░░░░░░░░░░░░▒██
            ▒█████▓▓▓▓▓▓▓▓▓██████████████████▒▒▒░░░░▒█████████▓▓▓▒░░░░░░░░░░░░░▒█▓
            ▓█████▓▓▓▓▓▓▓▓██████████████████▓▓░░░░░░░█████████████░░░░░░░░░░░░░▓█▓
            ▓████▓▓▓▓▓▓▓▓█████████████████████▓░░░░░▒█████████████░░░░░░░░░░░░░▓█▓
            ▒███▓▓▓▓▓▓▓▓███████████████████████▓░░░░▓▓▓███████████▒░░░░░░░░░░░░██▓
            ▓███▓▓▓▓▓▓▓█████████████████████████▒░░░▓▓████████████▒░░░░░░░░░░░░██▒
            ▒███▓▓▓▓▓▓▓█████████████████████████▓▓▒░███▓██████████░░░░░░░░░░░░░██▒
            ░▓██▓▓▓▓▓▓▓███████████████████████████▓▒██▓▓██████████▒░░░░░░░░░░░░██▒
            ▒▒██▓▓▓▓▓▓▓▓████████████████████████▓█████▓▓███████████▓░░░░░░░░░░▒██▒
            ▒▒▓██▓▓▓▓▓▓██████████████████████████▓████▓▓███████████▒░░░░░░░░░░▒█▓▓
            ▓▒▒██▓████████████████████████████████▓▓▓███████████████░░░░░░░░░░▓█▓▓
            ▒░░▓███████████████████████████████████████████████████▓░░░░░░░░░░▓█▓▓
            ▒▒▒▒███████████████████████████████████████████████████▒░░░░░░░░░░▓█▓▓
            ░░▒▓▓██████████████████████████████████████████████████▒░░░░░░░░░░██▓▓
            ▒░░▒▓████████████████████████████████████████████████▒▒▒░░░░░░░░░░██▓█
            ▒░░░░▓████████████████████████████████████████████████▓█▒░░░░░░░░░████
            ▒▒▒▒▒▒███████████████████████████████████████████████████▓▒░░░░░▒▒████
            ▒▒▒▒▒▒▓█████████████████████████████████████████████████████▓▒░▒▒▓████
            ▒▒▒▒▒▒▒▓██████████████████████████████████████████████▓▓▓▓▒▒░░░░▒▓████
            ░░▒▒▒▒▒▓█████████████████████████████████████████▓▓▓▓▓▒▒▓▓▓▒▒░░░▒▓████
            ▒▓▓███████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▓████
            █████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█████
                    """)
            print("Well I am not going to help you\n but you can always fill out this form")            
            self.help()
            
        #(Ask Question) Will activate Path 1
        elif class_label_map[max_class] == "Escalation to Human" and max_conf > confidence_lvl:
            print("""\                                                     
            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░█▓░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░▓▓▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▓░░░░░░░░░░▒▒▒▒▓▓▓▒▒░░░░░░░░░░░░░░▒▓█▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▓▓▒░░░░░▒▓▓▓▓▓▓▓▓▓▓▓▓▒░░░░░░░▒▒▒▒░▓██▓░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▓▓██▒░░░▒▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒░░░░░▓▓▓▓████▒░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▓▓▓█▓▒░▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒░░▒▒▒░▒██████▓░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓▓██████▓▓▓▓▓░▒▒▒░░░▓▓▓▓▓▓▓▓▓▓███▓▓░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▒▓▓▓▓▓██▓▓▓▓█▓▓▓▓▓▓▓▓▒▓▓▓▓▓▓▓▓█▓▓▓▒░░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░░▓▓▓▓██▓▓██▒▓▓▓▓▓▓▓▓░▒▓███▓▓▓██▓▒░▒▒░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░░▒░▓████▓██▓░▒▓▓▓▓▓▓▓░░░▒██▓▓▓█▓▓░░▒░▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▒░▒▓████▓██▒░░▒▓▓▓▓▓░░░░▒▒██▓▓█▓▓▓░░░░▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒░░▓█████▓██▓▒▒▒▒▓█▓█▒▓███▓████▒▒▓▓▓▒░░░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▒▓█████████▓████▓███▓▓█▓▓▒███▓░▒▓▓▓▓▒▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░░▓▓▓███████▓▓▒▓▓▓▓█▒▒▓▓▓▓▓▓▓██▒▒▓▓▓▓▒▒▒▒░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒▓▒▒▓▓██▓██▓█▓▒▒▓▒▒░░░░▒▒▒░▒▓█▓▓▓▓▓█▓▓▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░▒▓░░▒▓██▓▓▓▓█▓█▒░░░░░░░▒▒░░░▓▓▓▓▓▓▓▓▓█▓▓▒░░░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒░░▓███▓▓▓▓█▓█▓▒░░░▓▒▒▒▒░░▓▓▓▓▓▓▓▓▓▓▓█▓▓▒░░▒░░░░░░░░░░░░
            ░░░░░░░░░░░░░░▒░▒█▓▓█▓▓▓▓███▓▓▒▒▒░░░░░░▓█▓▓▓▓▓▓▓▓▓▓▒▒▓▒▒░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓▓▒▒▓▓▓▓▓████▓██▓▓▓▒▒▓▓████▓▓▓▓▓▓▓▓▓░░▒▒░░░░░░░░░░░░░░
            ░░░░░░░░░░░░░░░▒▓░░░░▓▓▓▓███████████████████▓▓▓▓▓▓▓▓░░▒▒░░░░░░░░░░░░██
            ░▒░░░░░░░░░░░░░░▓▒▒▒░▓▓▓███████████████████▓██▓▓▓▓▓▒░░░░░░░░░░░░░░░▒██
            ▒░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓███████████▓▓▓▓▓▓▒░▓█████▓▓▓▒░░░░░░░░░░░░░░░░░▒██
            ▒█████▓▓▓▓▓▓▓▓▓██████████████████▒▒▒░░░░▒█████████▓▓▓▒░░░░░░░░░░░░░▒█▓
            ▓█████▓▓▓▓▓▓▓▓██████████████████▓▓░░░░░░░█████████████░░░░░░░░░░░░░▓█▓
            ▓████▓▓▓▓▓▓▓▓█████████████████████▓░░░░░▒█████████████░░░░░░░░░░░░░▓█▓
            ▒███▓▓▓▓▓▓▓▓███████████████████████▓░░░░▓▓▓███████████▒░░░░░░░░░░░░██▓
            ▓███▓▓▓▓▓▓▓█████████████████████████▒░░░▓▓████████████▒░░░░░░░░░░░░██▒
            ▒███▓▓▓▓▓▓▓█████████████████████████▓▓▒░███▓██████████░░░░░░░░░░░░░██▒
            ░▓██▓▓▓▓▓▓▓███████████████████████████▓▒██▓▓██████████▒░░░░░░░░░░░░██▒
            ▒▒██▓▓▓▓▓▓▓▓████████████████████████▓█████▓▓███████████▓░░░░░░░░░░▒██▒
            ▒▒▓██▓▓▓▓▓▓██████████████████████████▓████▓▓███████████▒░░░░░░░░░░▒█▓▓
            ▓▒▒██▓████████████████████████████████▓▓▓███████████████░░░░░░░░░░▓█▓▓
            ▒░░▓███████████████████████████████████████████████████▓░░░░░░░░░░▓█▓▓
            ▒▒▒▒███████████████████████████████████████████████████▒░░░░░░░░░░▓█▓▓
            ░░▒▓▓██████████████████████████████████████████████████▒░░░░░░░░░░██▓▓
            ▒░░▒▓████████████████████████████████████████████████▒▒▒░░░░░░░░░░██▓█
            ▒░░░░▓████████████████████████████████████████████████▓█▒░░░░░░░░░████
            ▒▒▒▒▒▒███████████████████████████████████████████████████▓▒░░░░░▒▒████
            ▒▒▒▒▒▒▓█████████████████████████████████████████████████████▓▒░▒▒▓████
            ▒▒▒▒▒▒▒▓██████████████████████████████████████████████▓▓▓▓▒▒░░░░▒▓████
            ░░▒▒▒▒▒▓█████████████████████████████████████████▓▓▓▓▓▒▒▓▓▓▒▒░░░▒▓████
            ▒▓▓███████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▓████
            █████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█████
                    """)
            print({max_class})
            print("You think I’m dumb or something?\n its clear that you just lied to me, now give me the damn information\nyou are dead anyways...")              
            #print(f"Current Confidence Lvl to pass is {confidence_lvl}\nthis AI current Confidence is {max_conf:.4f}")
            self.escalate_to_human()
            
        #(Act Weird) Will activate Path 2.1 or Path 2
        elif class_label_map[max_class] == "Request Joke" and max_conf > confidence_lvl:
            #print({max_class})
            print("What? what are you saying???\nI think I’m gonna get the manager here...")  
            #print(f"Current Confidence Lvl to pass is {confidence_lvl}\nthis AI current Confidence is {max_conf:.4f}")
            #get_joke(self)
            self.help()
            
        #(Act Weird) Will activate Path 2.1 or Path 2
        elif class_label_map[max_class] == "Random Nonsense" and max_conf > confidence_lvl:
            #print({max_class})
            print("...\nI think I’m gonna get the manager here...")  
            #print(f"Current Confidence Lvl to pass is {confidence_lvl}\nthis AI current Confidence is {max_conf:.4f}")
            #get_joke(self)z
            self.outcome_4()
        
        #(Give name) Will activate Path 0 - Game Over
        elif class_label_map[max_class] == "Positive Confirmation" and max_conf > confidence_lvl:
            #print({max_class})
            print("""\                                                     
                                                  .         .                          
    ,o888888o.             .8.                   ,8.       ,8.          8 8888888888   
   8888     `88.          .888.                 ,888.     ,888.         8 8888         
,8 8888       `8.        :88888.               .`8888.   .`8888.        8 8888         
88 8888                 . `88888.             ,8.`8888. ,8.`8888.       8 8888         
88 8888                .8. `88888.           ,8'8.`8888,8^8.`8888.      8 888888888888 
88 8888               .8`8. `88888.         ,8' `8.`8888' `8.`8888.     8 8888         
88 8888   8888888    .8' `8. `88888.       ,8'   `8.`88'   `8.`8888.    8 8888         
`8 8888       .8'   .8'   `8. `88888.     ,8'     `8.`'     `8.`8888.   8 8888         
   8888     ,88'   .888888888. `88888.   ,8'       `8        `8.`8888.  8 8888         
    `8888888P'    .8'       `8. `88888. ,8'         `         `8.`8888. 8 888888888888 
                                                                         
    ,o888888o.     `8.`888b           ,8' 8 8888888888   8 888888888o.   
 . 8888     `88.    `8.`888b         ,8'  8 8888         8 8888    `88.  
,8 8888       `8b    `8.`888b       ,8'   8 8888         8 8888     `88  
88 8888        `8b    `8.`888b     ,8'    8 8888         8 8888     ,88  
88 8888         88     `8.`888b   ,8'     8 888888888888 8 8888.   ,88'  
88 8888         88      `8.`888b ,8'      8 8888         8 888888888P'   
88 8888        ,8P       `8.`888b8'       8 8888         8 8888`8b       
`8 8888       ,8P         `8.`888'        8 8888         8 8888 `8b.     
 ` 8888     ,88'           `8.`8'         8 8888         8 8888   `8b.   
    `8888888P'              `8.`          8 888888888888 8 8888     `88. 
                    """)
            print("Great! You are dead\nYou screwed up some may say, try again,\nalthough maybe you cant(?) ")
            #print(f"Current Confidence Lvl to pass is {confidence_lvl}\nthis AI current Confidence is {max_conf:.4f}")
            self.respond_postive_confirmation()
            exit()
        else: 
            print(f"...Ok nice try there trying to break free from here, I think you shoulg go...here!")
            
            coin_toss = ['option_1',"option_2","option_3","option_4"]           
            coin_toss_result = random.choice(coin_toss)
            #print(coin_toss_result)  # Print the randomly chosen response
            # Check the selected response
            if coin_toss_result == 'option_1':
                self.outcome_1()
            elif coin_toss_result == 'option_2':
                self.outcome_2()
            elif coin_toss_result == 'option_3':
                self.outcome_3()
            elif coin_toss_result == 'option_4':
                self.outcome_4()
            
if __name__ == "__main__":
    intent_bot = MyChatbot()
    intent_bot.greeting()
    print("""                                                     
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▒▒░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░█▓░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▒░░░░░░░░░░░░░░░░▒▒▒▒░░░░░░░░░░░░░░▓▓▓▒░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓░░░░░░░░░░░░░░░▒▒▒▒▒░░░░░░░░░░░░░▒▓█▓▒░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓▓▒░░░░░▒▒▒▒▒░▒▓▓▒▒▒▒▒░░░░░░░▒▒▒▒░▓██▓░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░▓▓██▒░░░▒▒▓▓▒▒▓▒▒▒░░░░░░░░░░░░▓▓▓▓████▒░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▓▓▓█▓▒░▓▓▓▒▒▓▓▓▒▓▒░░░▒░░░░░▒░▒██████▓░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒▓▓██████▓▓▓▓▓▓▒▓▒▓▓▒▓▒░░░░▒▓▓▓███▓▓░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░▒▓▓▓▓▓█▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▓▒▒▓▓▓▓▒░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░░▓▓▓▓█▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▓█▓▒░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░░▒░▓▓▓▓▓█▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▓▒░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░▒░▒▒▒▓█▓████▓▓▓▓▓█▓▓▓▓▓▓▓█▓█▓▒░░▓░░░░░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒░░▒▒▒█▓▓▓████▓████████▓▓▓███▓░░░▒▒░░▒░░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒░▒▒▓██▓▓▓█▓█▓██▓▒▒░░▓▓▓█▓▓▓▓▓▒░░░█▓░░▒▒░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▒▓▓█▓██▓▓▓█▓▒▓▒▓▒░▓▒░▓▒░░▒▒▒▓▓░▒▓░▒░░░▒▒▒░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░▓██▓▓███▓▓▓▓▓▒▒▒▒▒▒░░░▒▒▒▒▒▒▓▓░▒█▓░▒░▒░▒░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░▒▓▓█▓▓▓███▓▓▓▓▓▒▒▒▒▒░░░░░░░░░▒██▒░▓█▓▒▒░▒▒░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░▓░▒█▓▓▓██▓▓▓▓▓▓▓▒░░░░▒▒▒░░░░▒▓██▒░▒▓██▒░▒▓▒░▒░░░░░░░░░░░░
        ░░░░░░░░░░░░▒▒▒░▒█▓███▓▓▓▓█▓▓▓▓▒▒░░░░░░▒▓▓▓▓█▓░▒▓█▓▓█▓▓▒░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░▒▓▓████▓▒▓███▓██▓▓▓▒▒▒▒▓█▓▓▓▓▓▓▓▒████▓░░░░░░░░░░░░░░░░
        ░░░░░░░░░░░░░░░░▒░▓▓▒▓▓▓▓▓▓▓████████▓█████▓▒▓██▓▓▓█▒▓▓▓▒░░░░░░░░░░░░██
        ░▒░░░░░░░░░░░░░▒▒▒▓▓▒▓▓▓███▓▓█████████████▓▒█▓▒░▓▓▒░░░░░░░░░░░░░░░░▒██
        ▒░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▓▓██████▓███▓▓▓▓▓▓▒░▓██████▓▓▒░░░░░░░░░░░░░░░░░▒██
        ▒█████▓▓▓▓▓▓▓▓▓██████████████████▒▒▒░░░░▒█████████▓▓▓▒░░░░░░░░░░░░░▒█▓
        ▓█████▓▓▓▓▓▓▓▓██████████████████▓▓░░░░░░░█████████████░░░░░░░░░░░░░▓█▓
        ▓████▓▓▓▓▓▓▓▓█████████████████████▓░░░░░▒█████████████░░░░░░░░░░░░░▓█▓
        ▒███▓▓▓▓▓▓▓▓███████████████████████▓░░░░▓▓▓███████████▒░░░░░░░░░░░░██▓
        ▓███▓▓▓▓▓▓▓█████████████████████████▒░░░▓▓████████████▒░░░░░░░░░░░░██▒
        ▒███▓▓▓▓▓▓▓█████████████████████████▓▓▒░███▓██████████░░░░░░░░░░░░░██▒
        ░▓██▓▓▓▓▓▓▓▓██████████████████████████▓▒██▓▓██████████▒░░░░░░░░░░░░██▒
        ▒▒██▓▓▓▓▓▓▓▓████████████████████████▓█████▓▓███████████▓░░░░░░░░░░▒██▒
        ▒▒▓██▓▓▓▓▓▓██████████████████████████▓████▓▓███████████▒░░░░░░░░░░▒█▓▓
        ▓▒▒██▓████▓███████████████████████████▓▓▓███████████████░░░░░░░░░░▓█▓▓
        ▒░░▓███████████████████████████████████████████████████▓░░░░░░░░░░▓█▓▓
        ▒▒▒▒███████████████████████████████████████████████████▒░░░░░░░░░░▓█▓▓
        ░░▒▓▓██████████████████████████████████████████████████▒░░░░░░░░░░██▓▓
        ▒░░▒▓████████████████████████████████████████████████▒▒▒░░░░░░░░░░██▓▓
        ▒░░░░▓████████████████████████████████████████████████▓█▒░░░░░░░░░████
        ▒▒▒▒▒▒███████████████████████████████████████████████████▓▒░░░░░▒▒████
        ▒▒▒▒▒▒▓█████████████████████████████████████████████████████▓▒▒▒▒▓████
        ▒▒▒▒▒▒▒▓██████████████████████████████████████████████▓▓▓▓▓▒░░░░▒▓████
        ░░▒▒▒▒▒▓█████████████████████████████████████████▓▓▓▓▓▒▒▓▓▓▒▒░░░▒▓████
        ▒▓▓███████████████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒▓████
        █████████████████████████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓█████
                    """)
    response = 'Hey yeah welcome to hell, whatever, I need your Name and Blood Type here and here...\n[Enter to Pass Page]'

    while intent_bot.conversation_is_active:
        response = intent_bot.respond(response)