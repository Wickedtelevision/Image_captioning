import os
import time
import re
import sys

LOG_FILE = "train_log.txt"
CHECKPOINT_DIR = "checkpoints_vi"

def clear_console():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    while True:
        clear_console()
        print("=== EVCap Training Progress Monitor ===")
        print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 50)
        
        # 1. Check checkpoints
        if os.path.exists(CHECKPOINT_DIR):
            files = sorted([f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.pt')])
            print(f"Checkpoints saved: {len(files)}")
            for f in files:
                sz = os.path.getsize(os.path.join(CHECKPOINT_DIR, f)) / 1024 / 1024
                print(f"  - {f} ({sz:.1f} MB)")
        else:
            print(f"No checkpoint directory ({CHECKPOINT_DIR}) yet.")
            
        print("-" * 50)
        
        # 2. Parse log
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            
            # Extract basic info
            train_lines = [l for l in lines if "Train Epoch" in l]
            if train_lines:
                latest = train_lines[-1].strip()
                print("Latest Log Output:")
                print(latest)
                
                # Try to parse
                # Example: Train Epoch: [0]  [  50/6740]  eta: 1:24:00  lr: 0.000100  loss: 10.5123
                m_epoch = re.search(r'Train Epoch:\s*\[(\d+)\]', latest)
                m_step = re.search(r'\[\s*(\d+)/(\d+)\]', latest)
                m_eta = re.search(r'eta:\s*([\d:]+)', latest)
                m_loss = re.search(r'loss:\s*([\d.]+)', latest)
                
                if m_epoch and m_step:
                    epoch = int(m_epoch.group(1))
                    step = int(m_step.group(1))
                    total_steps = int(m_step.group(2))
                    pct = (step / total_steps) * 100
                    
                    print("\n[ STATUS ]")
                    print(f" -> Current Epoch : {epoch}")
                    print(f" -> Progress step : {step} / {total_steps} ({pct:.1f}%)")
                    if m_loss: print(f" -> Current Loss  : {m_loss.group(1)}")
                    if m_eta:  print(f" -> ETA (Epoch)   : {m_eta.group(1)}")
            else:
                print("Training has not started logging epochs yet (might still be loading models...).")
                if len(lines) > 0:
                    print("Last log line:", lines[-1].strip())
                    
        else:
            print(f"Log file '{LOG_FILE}' not found.")
            print("Are you running your training command with output redirection?")
            print("Note: You should start training like this:")
            print("      python train_evcap_vi.py > train_log.txt 2>&1")
            
        print("\nPress Ctrl+C to exit. Refreshing in 5 seconds...")
        time.sleep(5)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExited monitor.")
