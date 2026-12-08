from backend.contract import DatasetInfo, DatasetType
from backend.profiling.csv_profile import profile_csv
from backend.profiling.image_profile import profile_images

info = DatasetInfo(dataset_id="t", user_id="u", name="ss.csv",
                   type=DatasetType.CSV, path="C:/personnel/3DNI/FeedME/projet/data/uploads/ss.csv")
#info = DatasetInfo(dataset_id="t", user_id="u", name="Img",
#                   type=DatasetType.CSV, path="C:/personnel/3DNI/FeedME/projet/data/uploads/Img")
print(profile_csv(info).model_dump_json(indent=2))