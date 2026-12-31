import React from "react";
import { Composition } from "remotion";
import { CyberRacerBench } from "./CyberRacerBench";

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="CyberRacerBench"
      component={CyberRacerBench}
      durationInFrames={300}
      fps={30}
      width={1920}
      height={1080}
    />
  );
};
