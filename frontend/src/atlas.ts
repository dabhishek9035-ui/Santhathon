import conditions from "./atlas-data.json";
export const atlas = conditions;
export const specimen = (code: string) => `/specimens/${code}.jpg`;
export const guidanceUrl = "https://www.aad.org/public/diseases/skin-cancer";

