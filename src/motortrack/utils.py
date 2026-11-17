# functions that make it easier to have overview and mimize errors
def wrap_angle(angle):
    return(np.arctan2(np.sin(angle),np.cos(angle)))

idx_filter = dict(px=0,py=1,psi=2,v=3,a=4,w=5)
idx_true = dict(x=0,y=1,psi=2,v=3,phi=4,a=5)



