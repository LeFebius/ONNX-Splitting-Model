#!/usr/bin/env python3
import subprocess
import time
import sys
import shutil

def check_xdotool():
    """Controlla se xdotool è installato"""
    if not shutil.which('xdotool'):
        print("ERRORE: xdotool non è installato!")
        print("Installalo con: sudo apt install xdotool")
        return False
    return True

def auto_type_xdotool(text, delay=50):
    """
    Simula la digitazione usando xdotool
    
    Args:
        text (str): Il testo da digitare
        delay (int): Ritardo tra caratteri in millisecondi
    """
    print(f"Inizio digitazione tra 5 secondi...")
    print("Posizionati nel campo dove vuoi scrivere!")
    
    # Countdown
    for i in range(5, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    
    print("Inizio digitazione!")
    
    # Usa xdotool per digitare
    try:
        # Metodo 1: Tutto in una volta (più veloce)
        subprocess.run(['xdotool', 'type', '--delay', str(delay), text], check=True)
        
    except subprocess.CalledProcessError as e:
        print(f"Errore durante la digitazione: {e}")
        return False
    
    return True

def auto_type_char_by_char(text, delay=0.05):
    """
    Alternativa: carattere per carattere con xdotool
    """
    print(f"Inizio digitazione tra 5 secondi...")
    print("Posizionati nel campo dove vuoi scrivere!")
    
    for i in range(5, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    
    print("Inizio digitazione!")
    
    for i, char in enumerate(text):
        try:
            if char == '\n':
                subprocess.run(['xdotool', 'key', 'Return'], check=True)
            elif char == '\t':
                subprocess.run(['xdotool', 'key', 'Tab'], check=True)
            else:
                subprocess.run(['xdotool', 'type', char], check=True)
            
            time.sleep(delay)
            
            # Mostra progresso ogni 100 caratteri
            if (i + 1) % 100 == 0:
                print(f"Progresso: {i + 1}/{len(text)} caratteri")
                
        except subprocess.CalledProcessError as e:
            print(f"Errore al carattere {i}: {e}")
            return False
    
    return True

def main():
    if not check_xdotool():
        return
    
    if len(sys.argv) < 2:
        print("Uso: python auto_typer.py 'il tuo testo qui'")
        print("Oppure: python auto_typer.py --file nome_file.txt")
        return
    
    # Controlla se si vuole leggere da file
    if sys.argv[1] == "--file" and len(sys.argv) > 2:
        try:
            with open(sys.argv[2], 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"Letto testo dal file: {sys.argv[2]}")
        except FileNotFoundError:
            print(f"File {sys.argv[2]} non trovato!")
            return
        except UnicodeDecodeError:
            print(f"Errore nella codifica del file. Prova a salvarlo in UTF-8")
            return
    else:
        # Prende tutto il testo dagli argomenti
        text = ' '.join(sys.argv[1:])
    
    print(f"Lunghezza testo: {len(text)} caratteri")
    
    # Scegli il metodo
    method = input("Metodo: [1] Veloce (tutto insieme) o [2] Lento (carattere per carattere)? [1]: ")
    
    if method == "2":
        # Metodo carattere per carattere
        try:
            speed = input("Velocità digitazione (default 0.05s tra caratteri): ")
            delay = float(speed) if speed else 0.05
        except ValueError:
            delay = 0.05
        
        success = auto_type_char_by_char(text, delay)
    else:
        # Metodo veloce
        try:
            speed = input("Ritardo tra caratteri in ms (default 50ms): ")
            delay = int(speed) if speed else 50
        except ValueError:
            delay = 50
        
        success = auto_type_xdotool(text, delay)
    
    if success:
        print("\nDigitazione completata!")
    else:
        print("\nDigitazione fallita!")

if __name__ == "__main__":
    main()