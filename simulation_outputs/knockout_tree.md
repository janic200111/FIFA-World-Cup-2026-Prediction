# World Cup 2026 simulation tree

Champion: **Netherlands**

```mermaid
flowchart LR
  M73["Round of 32 73<br/>Mexico 2-1 Switzerland<br/>Winner: Mexico"]
  M74["Round of 32 74<br/>Brazil 2-1 Sweden<br/>Winner: Brazil"]
  M75["Round of 32 75<br/>Germany 2-1 Canada<br/>Winner: Germany"]
  M76["Round of 32 76<br/>Netherlands 2-1 Haiti<br/>Winner: Netherlands"]
  M77["Round of 32 77<br/>Côte d'Ivoire 2-1 Norway<br/>Winner: Côte d'Ivoire"]
  M78["Round of 32 78<br/>Iraq 2-1 Egypt<br/>Winner: Iraq"]
  M79["Round of 32 79<br/>South Korea 2-1 Senegal<br/>Winner: South Korea"]
  M80["Round of 32 80<br/>Ghana 2-1 Argentina<br/>Winner: Ghana"]
  M81["Round of 32 81<br/>Iran 2-1 South Africa<br/>Winner: Iran"]
  M82["Round of 32 82<br/>Australia 2-1 Ecuador<br/>Winner: Australia"]
  M83["Round of 32 83<br/>Portugal 2-1 Croatia<br/>Winner: Portugal"]
  M84["Round of 32 84<br/>Uruguay 2-1 Austria<br/>Winner: Uruguay"]
  M85["Round of 32 85<br/>Qatar 2-1 Tunisia<br/>Winner: Qatar"]
  M86["Round of 32 86<br/>USA 2-1 New Zealand<br/>Winner: USA"]
  M87["Round of 32 87<br/>Jordan 1-1 Spain<br/>Winner: Spain"]
  M88["Round of 32 88<br/>Uzbekistan 2-1 England<br/>Winner: Uzbekistan"]
  M89["Round of 16 89<br/>Mexico 1-2 Germany<br/>Winner: Germany"]
  M90["Round of 16 90<br/>Brazil 2-1 Côte d'Ivoire<br/>Winner: Brazil"]
  M91["Round of 16 91<br/>Netherlands 2-1 Iraq<br/>Winner: Netherlands"]
  M92["Round of 16 92<br/>South Korea 2-2 Ghana<br/>Winner: Ghana"]
  M93["Round of 16 93<br/>Portugal 1-2 Uruguay<br/>Winner: Uruguay"]
  M94["Round of 16 94<br/>Iran 2-2 Australia<br/>Winner: Australia"]
  M95["Round of 16 95<br/>USA 1-2 Uzbekistan<br/>Winner: Uzbekistan"]
  M96["Round of 16 96<br/>Qatar 1-2 Spain<br/>Winner: Spain"]
  M97["Quarter-final 97<br/>Germany 2-2 Brazil<br/>Winner: Germany"]
  M98["Quarter-final 98<br/>Uruguay 1-1 Australia<br/>Winner: Australia"]
  M99["Quarter-final 99<br/>Netherlands 2-1 Ghana<br/>Winner: Netherlands"]
  M100["Quarter-final 100<br/>Uzbekistan 2-1 Spain<br/>Winner: Uzbekistan"]
  M101["Semi-final 101<br/>Germany 2-2 Australia<br/>Winner: Australia"]
  M102["Semi-final 102<br/>Netherlands 2-2 Uzbekistan<br/>Winner: Netherlands"]
  M103["Third-place playoff 103<br/>Germany 2-1 Uzbekistan<br/>Winner: Germany"]
  M104["Final 104<br/>Australia 1-2 Netherlands<br/>Winner: Netherlands"]
  M73 --> M89
  M75 --> M89
  M74 --> M90
  M77 --> M90
  M76 --> M91
  M78 --> M91
  M79 --> M92
  M80 --> M92
  M83 --> M93
  M84 --> M93
  M81 --> M94
  M82 --> M94
  M86 --> M95
  M88 --> M95
  M85 --> M96
  M87 --> M96
  M89 --> M97
  M90 --> M97
  M93 --> M98
  M94 --> M98
  M91 --> M99
  M92 --> M99
  M95 --> M100
  M96 --> M100
  M97 --> M101
  M98 --> M101
  M99 --> M102
  M100 --> M102
  M101 --> M103
  M102 --> M103
  M101 --> M104
  M102 --> M104
```

## Round of 32
- Match 73: Mexico 2-1 Switzerland -> Mexico
- Match 74: Brazil 2-1 Sweden -> Brazil
- Match 75: Germany 2-1 Canada -> Germany
- Match 76: Netherlands 2-1 Haiti -> Netherlands
- Match 77: Côte d'Ivoire 2-1 Norway -> Côte d'Ivoire
- Match 78: Iraq 2-1 Egypt -> Iraq
- Match 79: South Korea 2-1 Senegal -> South Korea
- Match 80: Ghana 2-1 Argentina -> Ghana
- Match 81: Iran 2-1 South Africa -> Iran
- Match 82: Australia 2-1 Ecuador -> Australia
- Match 83: Portugal 2-1 Croatia -> Portugal
- Match 84: Uruguay 2-1 Austria -> Uruguay
- Match 85: Qatar 2-1 Tunisia -> Qatar
- Match 86: USA 2-1 New Zealand -> USA
- Match 87: Jordan 1-1 Spain -> Spain after expected goals tie-break
- Match 88: Uzbekistan 2-1 England -> Uzbekistan

## Round of 16
- Match 89: Mexico 1-2 Germany -> Germany
- Match 90: Brazil 2-1 Côte d'Ivoire -> Brazil
- Match 91: Netherlands 2-1 Iraq -> Netherlands
- Match 92: South Korea 2-2 Ghana -> Ghana after expected goals tie-break
- Match 93: Portugal 1-2 Uruguay -> Uruguay
- Match 94: Iran 2-2 Australia -> Australia after expected goals tie-break
- Match 95: USA 1-2 Uzbekistan -> Uzbekistan
- Match 96: Qatar 1-2 Spain -> Spain

## Quarter-final
- Match 97: Germany 2-2 Brazil -> Germany after expected goals tie-break
- Match 98: Uruguay 1-1 Australia -> Australia after expected goals tie-break
- Match 99: Netherlands 2-1 Ghana -> Netherlands
- Match 100: Uzbekistan 2-1 Spain -> Uzbekistan

## Semi-final
- Match 101: Germany 2-2 Australia -> Australia after expected goals tie-break
- Match 102: Netherlands 2-2 Uzbekistan -> Netherlands after expected goals tie-break

## Third-place playoff
- Match 103: Germany 2-1 Uzbekistan -> Germany

## Final
- Match 104: Australia 1-2 Netherlands -> Netherlands
