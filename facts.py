"""Facts for the training questions: only well-established ones, with ambiguous cases left out.

Left out on purpose: the practice set's entities (Sidney Crosby, Jack Nicklaus, Bondi Beach,
Wawel Castle, Earl Scruggs, Eddie Van Halen); places claimed by two countries; people whose
birthplace is now in another country; capitals that are disputed or several words with an
ambiguous first token; and country names whose naming is unsettled for a judge (USA, UK, Korea).
"""

ATHLETE_SPORT = {
    "Roger Federer": "tennis", "Serena Williams": "tennis", "Rafael Nadal": "tennis", "Novak Djokovic": "tennis",
    "Tiger Woods": "golf", "Rory McIlroy": "golf", "Arnold Palmer": "golf",
    "Michael Phelps": "swimming", "Katie Ledecky": "swimming",
    "LeBron James": "basketball", "Michael Jordan": "basketball", "Kobe Bryant": "basketball", "Stephen Curry": "basketball",
    "Wayne Gretzky": "hockey", "Mario Lemieux": "hockey", "Alexander Ovechkin": "hockey",
    "Babe Ruth": "baseball", "Derek Jeter": "baseball", "Shohei Ohtani": "baseball",
    "Muhammad Ali": "boxing", "Mike Tyson": "boxing", "Floyd Mayweather": "boxing",
    "Sachin Tendulkar": "cricket", "Virat Kohli": "cricket", "Don Bradman": "cricket",
    "Simone Biles": "gymnastics", "Nadia Comaneci": "gymnastics",
    "Kelly Slater": "surfing", "Magnus Carlsen": "chess", "Garry Kasparov": "chess",
    "Lindsey Vonn": "skiing", 
    "Eddy Merckx": "cycling", "Jonah Lomu": "rugby",
    "Pelé": "soccer", "Diego Maradona": "soccer", "Lionel Messi": "soccer", "Mia Hamm": "soccer",
}

MUSICIAN_INSTRUMENT = {
    "Yo-Yo Ma": "cello", "Jacqueline du Pré": "cello", "Pablo Casals": "cello",
    "Jimi Hendrix": "guitar", "Eric Clapton": "guitar", "B.B. King": "guitar", "Andrés Segovia": "guitar",
    "Louis Armstrong": "trumpet", "Miles Davis": "trumpet", "Dizzy Gillespie": "trumpet",
    "John Coltrane": "saxophone", "Charlie Parker": "saxophone", "Sonny Rollins": "saxophone",
    "Ravi Shankar": "sitar", "Ringo Starr": "drums", "John Bonham": "drums", "Keith Moon": "drums", "Buddy Rich": "drums",
    "Itzhak Perlman": "violin", "Niccolò Paganini": "violin", "Joshua Bell": "violin",
    "Glenn Gould": "piano", "Lang Lang": "piano", "Vladimir Horowitz": "piano", "Thelonious Monk": "piano",
    "Benny Goodman": "clarinet", "James Galway": "flute", "Jaco Pastorius": "bass",
    "Larry Adler": "harmonica", "Bill Monroe": "mandolin", "Béla Fleck": "banjo",
}
INSTRUMENTS = sorted(set(MUSICIAN_INSTRUMENT.values()) | {"harp", "organ", "trombone", "accordion"})
SPORTS = sorted(set(ATHLETE_SPORT.values()))

LANDMARK_COUNTRY = {
    "the Eiffel Tower": "France", "the Louvre": "France", "Mont Saint-Michel": "France",
    "the Colosseum": "Italy", "the Leaning Tower of Pisa": "Italy", "the Trevi Fountain": "Italy",
    "the Sagrada Familia": "Spain", "the Alhambra": "Spain",
    "the Brandenburg Gate": "Germany", "Neuschwanstein Castle": "Germany",
    "the Acropolis": "Greece", "the Parthenon": "Greece",
    "the Kremlin": "Russia", "Red Square": "Russia",
    "the Taj Mahal": "India", "the Golden Temple": "India",
    "the Great Wall": "China", "the Forbidden City": "China", "the Terracotta Army": "China",
    "Mount Fuji": "Japan", "Fushimi Inari Shrine": "Japan",
    "Angkor Wat": "Cambodia", "Petra": "Jordan", "the Great Pyramid of Giza": "Egypt",
    "Machu Picchu": "Peru", "Christ the Redeemer": "Brazil", "Chichen Itza": "Mexico",
    "the Sydney Opera House": "Australia", "Uluru": "Australia", "the Great Barrier Reef": "Australia",
    "the CN Tower": "Canada", "Banff National Park": "Canada",
    "the Petronas Towers": "Malaysia", "the Hagia Sophia": "Turkey", "the Atomium": "Belgium",
    "the Rijksmuseum": "Netherlands", "the Little Mermaid statue": "Denmark", "Borobudur": "Indonesia",
    "Mount Kilimanjaro": "Tanzania", "the Moai of Easter Island": "Chile", "the Blue Lagoon": "Iceland",
    "Schönbrunn Palace": "Austria", "Lake Bled": "Slovenia", "the Plitvice Lakes": "Croatia",
    "the Cliffs of Moher": "Ireland", "Ha Long Bay": "Vietnam", "Wat Arun": "Thailand",
    "the Shwedagon Pagoda": "Myanmar", "the Belém Tower": "Portugal", "the Vasa Museum": "Sweden",
    "the Geirangerfjord": "Norway", "the Perito Moreno Glacier": "Argentina", "the Maasai Mara": "Kenya",
    "the Hassan II Mosque": "Morocco", "the Galápagos Islands": "Ecuador", "Tikal": "Guatemala",
}

PERSON_COUNTRY = {  # country of birth
    "Wolfgang Amadeus Mozart": "Austria", "Ludwig van Beethoven": "Germany", "Johann Sebastian Bach": "Germany",
    "Frédéric Chopin": "Poland", "Pyotr Tchaikovsky": "Russia", "Antonio Vivaldi": "Italy", "Giuseppe Verdi": "Italy",
    "Pablo Picasso": "Spain", "Salvador Dalí": "Spain", "Vincent van Gogh": "Netherlands", "Rembrandt": "Netherlands",
    "Leonardo da Vinci": "Italy", "Michelangelo": "Italy", "Claude Monet": "France", "Victor Hugo": "France",
    "Leo Tolstoy": "Russia", "Fyodor Dostoevsky": "Russia", "Johann Wolfgang von Goethe": "Germany",
    "Miguel de Cervantes": "Spain", "Confucius": "China", "Mahatma Gandhi": "India", "Rabindranath Tagore": "India",
    "Frida Kahlo": "Mexico", "Hayao Miyazaki": "Japan", "Akira Kurosawa": "Japan", "Jean Sibelius": "Finland",
    "Edvard Grieg": "Norway", "Henrik Ibsen": "Norway", "Hans Christian Andersen": "Denmark",
    "Nicolaus Copernicus": "Poland", "Ho Chi Minh": "Vietnam", "Gabriel García Márquez": "Colombia",
    "Pablo Neruda": "Chile", "Jorge Luis Borges": "Argentina", "Usain Bolt": "Jamaica",
    "Cristiano Ronaldo": "Portugal", "Lionel Messi": "Argentina", "Roger Federer": "Switzerland",
    "Novak Djokovic": "Serbia", "Rafael Nadal": "Spain", "Pelé": "Brazil",
}

COUNTRY_CAPITAL = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Portugal": "Lisbon",
    "Netherlands": "Amsterdam", "Belgium": "Brussels", "Austria": "Vienna", "Switzerland": "Bern",
    "Greece": "Athens", "Poland": "Warsaw", "Sweden": "Stockholm", "Norway": "Oslo", "Denmark": "Copenhagen",
    "Finland": "Helsinki", "Ireland": "Dublin", "Hungary": "Budapest", "Russia": "Moscow",
    "Turkey": "Ankara", "Egypt": "Cairo", "Kenya": "Nairobi", "Morocco": "Rabat", "Nigeria": "Abuja",
    "Japan": "Tokyo", "China": "Beijing", "Thailand": "Bangkok", "Vietnam": "Hanoi", "Indonesia": "Jakarta",
    "Philippines": "Manila", "Iran": "Tehran", "Iraq": "Baghdad", "Pakistan": "Islamabad", "Bangladesh": "Dhaka",
    "Australia": "Canberra", "Canada": "Ottawa", "Cuba": "Havana", "Peru": "Lima", "Chile": "Santiago",
    "Argentina": "Buenos Aires", "Venezuela": "Caracas", "Brazil": "Brasília",
    "Romania": "Bucharest", "Bulgaria": "Sofia", "Serbia": "Belgrade", "Croatia": "Zagreb", "Iceland": "Reykjavik",
    "Jordan": "Amman", "Lebanon": "Beirut", "Syria": "Damascus", "Afghanistan": "Kabul", "Nepal": "Kathmandu",
    "Cambodia": "Phnom Penh", "Ghana": "Accra", "Senegal": "Dakar", "Uganda": "Kampala",
    "Algeria": "Algiers", "Tunisia": "Tunis", "Ecuador": "Quito",
    "Slovenia": "Ljubljana", "Malaysia": "Kuala Lumpur",
}

COUNTRY_LANGUAGE = {  # main language, where it is not in doubt
    "France": "French", "Germany": "German", "Italy": "Italian", "Spain": "Spanish", "Portugal": "Portuguese",
    "Netherlands": "Dutch", "Greece": "Greek", "Poland": "Polish", "Sweden": "Swedish", "Norway": "Norwegian",
    "Denmark": "Danish", "Finland": "Finnish", "Russia": "Russian",
    "Turkey": "Turkish", "Japan": "Japanese", "China": "Chinese", "Thailand": "Thai", "Vietnam": "Vietnamese",
    "Indonesia": "Indonesian", "Iran": "Persian", "Egypt": "Arabic", "Brazil": "Portuguese", "Mexico": "Spanish",
    "Argentina": "Spanish", "Peru": "Spanish", "Chile": "Spanish", "Colombia": "Spanish", "Cuba": "Spanish",
    "Bulgaria": "Bulgarian", "Serbia": "Serbian", "Croatia": "Croatian",
    "Pakistan": "Urdu", "Bangladesh": "Bengali", "Mongolia": "Mongolian", "Austria": "German", "Morocco": "Arabic",
}

COUNTRY_CURRENCY = {
    "Japan": "yen", "China": "yuan", "India": "rupee", "Pakistan": "rupee", "Russia": "ruble", "Thailand": "baht",
    "Vietnam": "dong", "Indonesia": "rupiah", "Hungary": "forint", "Sweden": "krona",
    "Norway": "krone", "Denmark": "krone", "Turkey": "lira", "Brazil": "real", "Mexico": "peso", "Argentina": "peso",
    "Chile": "peso", "Colombia": "peso", "Philippines": "peso", "Egypt": "pound", "Nigeria": "naira",
    "Switzerland": "franc", "Peru": "sol",
    "Kenya": "shilling", "Morocco": "dirham", "Iran": "rial",
    "France": "euro", "Germany": "euro", "Italy": "euro", "Spain": "euro", "Portugal": "euro", "Greece": "euro",
    "Austria": "euro", "Ireland": "euro", "Finland": "euro", "Netherlands": "euro", "Belgium": "euro",
    "Canada": "dollar", "Australia": "dollar", "Jamaica": "dollar", "New Zealand": "dollar",
}

COUNTRY_CONTINENT = {
    **{c: "Europe" for c in ["France", "Germany", "Italy", "Spain", "Portugal", "Netherlands", "Belgium", "Austria",
                             "Switzerland", "Greece", "Poland", "Sweden", "Norway", "Denmark", "Finland", "Ireland",
                             "Hungary", "Ukraine", "Romania", "Bulgaria", "Serbia", "Croatia", "Iceland", "Slovenia"]},
    **{c: "Asia" for c in ["Japan", "China", "India", "Thailand", "Vietnam", "Indonesia", "Philippines", "Iran", "Iraq",
                           "Pakistan", "Bangladesh", "Jordan", "Lebanon", "Syria", "Afghanistan", "Nepal", "Cambodia",
                           "Mongolia", "Malaysia", "Myanmar"]},
    **{c: "Africa" for c in ["Egypt", "Kenya", "Morocco", "Nigeria", "Ghana", "Senegal", "Uganda", "Algeria", "Tunisia",
                             "Tanzania"]},
}
CONTINENTS = ["Europe", "Asia", "Africa", "Australia", "Antarctica"]

COLORS = {
    "a ripe banana": "yellow", "grass": "green", "a clear daytime sky": "blue", "fresh snow": "white",
    "coal": "black", "blood": "red", "a carrot": "orange", "a ripe tomato": "red", "a lemon": "yellow",
    "an emerald": "green", "milk": "white", "a crow": "black", "a ripe eggplant": "purple", "chocolate": "brown",
    "a flamingo": "pink", "a polar bear's fur": "white", "a sapphire": "blue", "a ruby": "red",
}
COLOR_POOL = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]

OPPOSITES = {
    "hot": "cold", "big": "small", "fast": "slow", "happy": "sad", "light": "dark", "early": "late",
    "open": "closed", "full": "empty", "hard": "soft", "rich": "poor", "young": "old", "strong": "weak",
    "wet": "dry", "loud": "quiet", "high": "low", "thick": "thin", "heavy": "light", "near": "far",
    "clean": "dirty", "true": "false", "win": "lose", "buy": "sell", "push": "pull", "up": "down",
}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

NAMES = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jack", "Karen", "Leo",
         "Maria", "Nina", "Oscar", "Paul", "Rosa", "Sam", "Tina", "Victor", "Wendy", "Omar", "Priya", "Hugo",
         "Lena", "Mateo", "Sofia", "Ivan", "Zara", "Yusuf"]
OBJECTS = ["cat", "dog", "lamp", "chair", "cup", "book", "vase", "clock", "plant", "box", "bottle", "candle",
           "hat", "shoe", "kettle"]
COMPARATIVES = [("taller", "shorter"), ("older", "younger"), ("faster", "slower"), ("heavier", "lighter"),
                ("stronger", "weaker")]

# The practice questions, left out of every training family (also by entity, above).
PRACTICE_EXCLUDE = {
    ("arith", "9 - 2"), ("day_after", "Friday"), ("day_before", "Sunday"), ("month_after", "June"),
}

# (work, role, creator's surname, creator's country of birth)
WORKS = [
    ("Don Quixote", "author", "Cervantes", "Spain"), ("War and Peace", "author", "Tolstoy", "Russia"),
    ("Crime and Punishment", "author", "Dostoevsky", "Russia"), ("Les Misérables", "author", "Hugo", "France"),
    ("Faust", "author", "Goethe", "Germany"), ("The Divine Comedy", "author", "Dante", "Italy"),
    ("A Doll's House", "author", "Ibsen", "Norway"), ("Gitanjali", "author", "Tagore", "India"),
    ("The Ugly Duckling", "author", "Andersen", "Denmark"), ("Hamlet", "author", "Shakespeare", "England"),
    ("Oliver Twist", "author", "Dickens", "England"), ("Pride and Prejudice", "author", "Austen", "England"),
    ("The Magic Flute", "composer", "Mozart", "Austria"), ("the Moonlight Sonata", "composer", "Beethoven", "Germany"),
    ("The Four Seasons", "composer", "Vivaldi", "Italy"), ("Swan Lake", "composer", "Tchaikovsky", "Russia"),
    ("Finlandia", "composer", "Sibelius", "Finland"), ("the Brandenburg Concertos", "composer", "Bach", "Germany"),
    ("Aida", "composer", "Verdi", "Italy"), ("the Peer Gynt Suite", "composer", "Grieg", "Norway"),
    ("the Minute Waltz", "composer", "Chopin", "Poland"), ("Guernica", "painter", "Picasso", "Spain"),
    ("The Persistence of Memory", "painter", "Dalí", "Spain"), ("the Mona Lisa", "painter", "Leonardo", "Italy"),
    ("Water Lilies", "painter", "Monet", "France"), ("The Night Watch", "painter", "Rembrandt", "Netherlands"),
    ("The Two Fridas", "painter", "Kahlo", "Mexico"), ("The Creation of Adam", "painter", "Michelangelo", "Italy"),
    ("Spirited Away", "director", "Miyazaki", "Japan"), ("Seven Samurai", "director", "Kurosawa", "Japan"),
]
ROLE_VERB = {"author": "wrote", "composer": "composed", "painter": "painted", "director": "directed"}

ANIMAL_YOUNG = {
    "cat": "kitten", "dog": "puppy", "cow": "calf", "horse": "foal", "sheep": "lamb", "kangaroo": "joey",
    "frog": "tadpole", "bear": "cub", "goose": "gosling", "pig": "piglet", "deer": "fawn",
    "swan": "cygnet", "owl": "owlet", "hen": "chick", "eagle": "eaglet", "goat": "kid", "lion": "cub",
}

TEAM_SIZE = {"soccer": "11", "basketball": "5", "hockey": "6", "baseball": "9", "cricket": "11", "rugby": "15"}

INSTRUMENT_FAMILY = {
    "cello": "strings", "guitar": "strings", "violin": "strings", "sitar": "strings", "bass": "strings",
    "mandolin": "strings", "banjo": "strings", "trumpet": "brass", "saxophone": "woodwind", "clarinet": "woodwind",
    "flute": "woodwind", "drums": "percussion",
}
INSTRUMENT_FAMILIES = ["strings", "brass", "woodwind", "percussion", "keyboard"]

LIST_CATEGORIES = {
    "animals": ["cat", "horse", "rabbit", "tiger", "zebra", "otter", "camel", "panda", "wolf", "goat", "eagle", "shark"],
    "fruits": ["apple", "mango", "cherry", "grape", "lemon", "peach", "banana", "plum", "melon", "orange", "kiwi", "pear"],
    "colors": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "black", "white", "gray", "gold"],
    "cities": ["Paris", "Tokyo", "Cairo", "Lima", "Oslo", "Rome", "Dublin", "Madrid", "Vienna", "Prague", "Berlin", "Seoul"],
}
