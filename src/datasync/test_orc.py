import easyocr
reader = easyocr.Reader(['ch_sim','en'])
result = reader.readtext('4.jpg', detail=0)
print(result)
"""[
    (
        [
            [
                np.int32(30), 
                np.int32(19)
            ], [
                np.int32(465), 
                np.int32(19)
            ], [
                np.int32(465), 
                np.int32(75)
            ], [
                np.int32(30), 
                np.int32(75)
            ]
        ], 
        '购买客户尊享会员服务', 
        np.float64(0.9712841771987605)
    ), (
        [[np.int32(39), np.int32(104)], [np.int32(456), np.int32(104)], [np.int32(456), np.int32(208)], [np.int32(39), np.int32(208)]], 
        '免 ||换|保', 
        np.float64(0.3137203349796101)
    ), (
        [[np.int32(34), np.int32(206)], [np.int32(148), np.int32(206)], [np.int32(148), np.int32(230)], [np.int32(34), np.int32(230)]], 
        '7天无理由退货', 
        np.float64(0.901883989292821)),
    (
        [[np.int32(181), np.int32(206)], [np.int32(315), np.int32(206)], [np.int32(315), np.int32(230)], [np.int32(181), np.int32(230)]], 
        '质量问题15天换新', np.float64(0.9488895827249755)), 
    ([[np.int32(348), np.int32(206)], [np.int32(468), np.int32(206)], [np.int32(468), np.int32(232)], [np.int32(348), np.int32(232)]], 
        '下单享3年质保', np.float64(0.9791474351359795)), 
    ([[np.int32(95), np.int32(265)], [np.int32(401), np.int32(265)], [np.int32(401), np.int32(325)], [np.int32(95), np.int32(325)]], 
    '认准官方旗舰店', np.float64(0.9024655833513827)), ([[np.int32(134), np.int32(318)], [np.int32(354), np.int32(318)], [np.int32(354), np.int32(344)], [np.int32(134), np.int32(344)]], 
    '买的放心,用的更加安心 !', np.float64(0.7202551274258855)), ([[np.int32(111), np.int32(403)], [np.int32(155), np.int32(403)], [np.int32(155), np.int32(443)], [np.int32(111), np.int32(443)]], 
    '正', np.float64(0.9912387947736079)), ([[np.int32(340), np.int32(396)], [np.int32(390), np.int32(396)], [np.int32(390), np.int32(448)], [np.int32(340), np.int32(448)]], 
    '联', np.float64(0.9990608514019641)), ([[np.int32(77), np.int32(469)], [np.int32(191), np.int32(469)], [np.int32(191), np.int32(505)], [np.int32(77), np.int32(505)]], 
    '官方正品', np.float64(0.8623064756393433)), ([[np.int32(308), np.int32(471)], [np.int32(424), np.int32(471)], [np.int32(424), np.int32(507)], [np.int32(308), np.int32(507)]], 
    '全国联保', np.float64(0.9793838262557983))]
"""
