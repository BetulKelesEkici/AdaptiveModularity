TODO:
- one cell diye bi kural yok artik

- Asagidaki modallerin grafik karşılastirmalari + foto


- tek katli FD core sabit egittimigzden 5 kere cikti kaydet - tepeden foto cek 2d -
--- FD_1x10x10x400_No1PlusForBuiltup_20250706_155109 - mavi sabit core - 42
--- FD_1x10x10x400_No1PlusForBuiltup_RandomCore_20250706_163722 - kirmizi - 80

 -- 5 foto
 -- grafikler -
        önce mavi tek
        sonra kirmizi  beraber
    -- ep_rew_mean
    -- ep_len_mean
    -- value_loss

- kirmizi **latest 3M daha devam

*** Kirmizi + Pembe biraz daha train edelim

-- + 5 resim
-- mavi + kirmizi + kirmizinin yeni hali beraber grafik

- core daha az random olacak - bu yukardakiler icin gecerli degil, kirmizi oldugu gibi devamke


---- Bundan sonra 8 katli egitim

-- Kac cekirdekle egildi
- CPU ile
- kac saat sürdü
- kac episode / kacta bi evaluate edildi vs

---- Tuning
- hyperparemetreler kayit edielcek

---- Tune edilenle training

- bunlarda foto üstü datalar olmasin - kenara not alabilriz.
- train edilirken örnegin her 50k episodeda bi last step fotosu
- train bittikten sonra bestin 10 / 20 / 50 vs adimda bi foto falan
- bunun random hali bi de

-- bestin son stepinin her katini ayri ayri koyalim
- gerekirse random i da koyariz

----

- checkpointlerin izometrik fotosunu kaydet - fotolarin üzerinde rewardlar yazsin
