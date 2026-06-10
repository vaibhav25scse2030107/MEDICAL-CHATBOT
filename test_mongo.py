import os
import urllib.parse
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

username = os.getenv("MONGO_USERNAME")
password = os.getenv("MONGO_PASSWORD")
host = os.getenv("MONGO_HOST")
app_name = os.getenv("MONGO_APP_NAME", "")

if not all([username, password, host]):
    print("ERROR: Missing MONGO_USERNAME, MONGO_PASSWORD, or MONGO_HOST in .env")
else:
    # Properly URL-encode the password to handle special characters like @
    encoded_password = urllib.parse.quote_plus(password)
    mongo_uri = f"mongodb+srv://{username}:{encoded_password}@{host}/?appName={app_name}"
    
    print(f"Connecting as user: {username}")
    print(f"Host: {host}")
    
    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        client.server_info()
        print("SUCCESS: Connected to MongoDB!")
        
        # Quick test: insert and read back
        db = client["ai_healthcare"]
        col = db["chat_history"]
        test_doc = {"_test": True, "msg": "connection_test"}
        col.insert_one(test_doc)
        print("SUCCESS: Test document inserted into ai_healthcare.chat_history")
        col.delete_one({"_test": True})
        print("SUCCESS: Test document cleaned up")
        
    except Exception as e:
        print(f"FAILED to connect: {e}")
