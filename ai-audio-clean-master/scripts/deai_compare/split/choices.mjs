import {deezer} from './parameters.mjs';

export const profiles={
  layered:{groups:'4+5+2',power:1,activity:true,second:.5,recovery:true,label:'Detailed',
    help:'Checks vocals and instruments with three models. Start here for a finished mix.'},
  speedy:{groups:'4',power:2,recovery:true,label:'Quick',
    help:'Downloads only the four-stem model. Try it for a first listen.'}
};
export function getProfile(mode){
  if(!Object.hasOwn(profiles,mode))throw Error('Choose a separation mode.');
  return profiles[mode];
}
export function modelsFor(profile){
  const groups=profile.groups.split('+');
  return Object.entries(deezer).filter(([key])=>groups.includes(key.split('.')[0])).map(([,v])=>v);
}
export function sizeMB(profile){
  return Math.round(modelsFor(profile).reduce((s,m)=>s+m.size,0)/1e6);
}
